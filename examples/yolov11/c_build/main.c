/******************************************************************************************************
 * @file        main.c
 * @brief       Camera_Tasks program for multi-camera video capture, streaming, and recording.
 *
 * @details     This program manages multiple cameras for real-time video capture, streaming over UDP,
 *              and local recording. It includes features such as dynamic file splitting, SD card
 *              management, RAM monitoring, and metadata overlay. The program ensures robust logging
 *              and suppresses all console output for seamless operation in embedded systems.
 *
 * @author      PhongNN
 * @date        09/05/2025
 * @version     3.0
 *
 * @copyright   Copyright (C) 2025 Aithings. All rights reserved.
 *              This software is proprietary and confidential. Unauthorized copying, distribution,
 *              or modification of this software, via any medium, is strictly prohibited without
 *              prior written permission from Aithings.
 *
 ******************************************************************************************************/
#include <sys/stat.h>
#include <gst/gst.h>
#include <gst/app/gstappsink.h>
#include <gst/app/gstappsrc.h>
#include <cairo/cairo.h>
#include <pthread.h>
#include <time.h>
#include <sys/time.h>
#include <string.h>
#include <stdio.h>
#include <signal.h>
#include <sys/statvfs.h>
#include <dirent.h>
#include <stdlib.h>
#include <sys/mount.h>
#include <unistd.h>
#include <sys/sysinfo.h>
#include <fcntl.h>
#include <sys/file.h> // For flock
#include <sys/resource.h>
#include <ctype.h>
#include <regex.h>
#include <sys/wait.h>
#include "ai_wrapper.h"
#include "image_drawing.h"

#define FW_VER "CAM-4.0"
#define LOG_ENABLE 1
#define PRINT_ENABLE 0
#define VIDEO_DURATION 180             // seconds
#define REQUIRED_RAM_KB 400000         // 400MB
#define REQUIRED_SD_STORAGE_KB 300000  // 300MB 60960000
#define RESERVED_SD_STORAGE_KB 1000000 // 1GB
#define RSS_THRESHOLD_KB 800000        // 800MB
#define MAX_RECORD_FILES 7680          // 4cams * (4days * 1440mins / 3 mins per video )
#define MAX_OPEN_FDS 950
#define AI_DETECTION_FPS 10

// Run AI only on this camera index and draw overlay on its stream
#define DETECT_CAM_INDEX 0
// Model path is relative to current working dir; keep consistent with cpp demo postprocess label path
#define AI_MODEL_PATH "./model/yolo11.rknn"

#define MAX_CAMERAS 4
#define WIDTH 1280
#define HEIGHT 720

#define DISPLAY_INFO_FILE "/root/display_info.txt"

#define LOG_DIR "/root/camera_service_log"

#define STS_RUNNING "RUNNING"
#define STS_STOPPED "STOPPED"
#define CAM_SERVICE_STATUS_FILE "/root/camera_service.sts"

#define SD_MOUNT_POINT "/run/media/mmcblk1p1"
#define SAVED_VIDEO_DIR SD_MOUNT_POINT "/savedvideo"
#define VIDEO_LIST_DIR SD_MOUNT_POINT "/video_list"
#define VIDEO_KEEP_DAYS 5 // Days to keep video files
#define LOG_KEEP_DAYS 36  // Days to keep video files

#define TAG_WARNING "WN"
#define TAG_ERROR "ERR"
#define TAG_NOTIFICATION "N"

#define AI_JSON_PATH "/root/ai_out_file.json"

// Mutex to serialize JSON file write across camera threads
static pthread_mutex_t g_ai_json_mutex = PTHREAD_MUTEX_INITIALIZER;

typedef struct
{
    char LicensePlate[16];
    char LicenseNum[16];
    char Name[64];
    char Longitude[16];
    char Latitude[16];
    char Speed[16];
    char Status[16];
} DisplayInfo;

typedef struct
{
    int cam_index;
    char *device;
    char *udp_ip;
    int udp_port;
    DisplayInfo display_info;
    char video_name[128]; // video file name
    GstElement *capture_pipeline;
    GstElement *appsink;
    GstElement *stream_pipeline;
    GstElement *stream_src;
    GstElement *udpsink;
    GstElement *record_pipeline;
    GstElement *record_src;
    GstElement *splitmuxsink;
    GstElement *playback_pipeline;
    int streaming_enabled;
    int recording_enabled;
    int playback_enabled;
    gboolean recording_active;
    gboolean streaming_active;
    time_t recording_start_time;
    unsigned long long frame_count; // Frame counter for video splitting
    // AI handle per camera
    ai_handle_t ai;
} CameraConfig;

typedef struct
{
    const char *file_path;
    const char *filename;
    int udp_port;
    const char *udp_ip;

} PlaybackConfig;

typedef struct
{
    char path[512];
    time_t mtime;
} FileEntry;

pthread_mutex_t video_delete_mutex = PTHREAD_MUTEX_INITIALIZER;

// Global variables
struct sysinfo sys_info;
long g_time_camtask_start = 0;
volatile sig_atomic_t exit_flag = 0;
int lock_fd = -1;
char *g_model_path = NULL;

// Serialize AI JSON writes across threads
static void write_ai_json_file(int cam_index, const ai_result_list_t *res)
{
    if (!res)
        return;
    pthread_mutex_lock(&g_ai_json_mutex);
    FILE *f = fopen(AI_JSON_PATH, "w");
    if (!f)
    {
        pthread_mutex_unlock(&g_ai_json_mutex);
        return;
    }

    time_t now = time(NULL);
    struct tm *t = localtime(&now);
    char ts[64];
    strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M:%S", t);

    fprintf(f, "{\n");
    fprintf(f, "  \"timestamp\": \"%s\",\n", ts);
    fprintf(f, "  \"cam_index\": %d,\n", cam_index);
    fprintf(f, "  \"objects\": [\n");
    for (int i = 0; i < res->count; ++i)
    {
        int x = res->det[i].left;
        int y = res->det[i].top;
        int w = res->det[i].right - res->det[i].left;
        int h = res->det[i].bottom - res->det[i].top;
        const char *label = yolo11_c_label(res->det[i].cls_id);
        fprintf(f, "    { \"cls\": \"%s\", \"id\": %d, \"score\": %.4f, \"bbox\": [%d,%d,%d,%d] }%s\n",
                label ? label : "unknown", res->det[i].cls_id, res->det[i].score, x, y, w, h,
                (i == res->count - 1) ? "" : ",");
    }
    fprintf(f, "  ]\n");
    fprintf(f, "}\n");
    fclose(f);
    pthread_mutex_unlock(&g_ai_json_mutex);
}

// Draw detection boxes and labels using Cairo on BGRx buffer
static void draw_ai_results(guint8 *data, int stride, const ai_result_list_t *res)
{
    if (!data || !res || res->count <= 0)
        return;
    cairo_surface_t *surface = cairo_image_surface_create_for_data(
        data, CAIRO_FORMAT_RGB24, WIDTH, HEIGHT, stride);
    cairo_t *cr = cairo_create(surface);

    cairo_set_line_width(cr, 2.0);
    for (int i = 0; i < res->count; ++i)
    {
        int x1 = res->det[i].left;
        int y1 = res->det[i].top;
        int x2 = res->det[i].right;
        int y2 = res->det[i].bottom;
        if (x1 >= WIDTH || y1 >= HEIGHT || x2 <= 0 || y2 <= 0)
            continue;
        if (x1 < 0)
            x1 = 0;
        if (y1 < 0)
            y1 = 0;
        if (x2 > WIDTH)
            x2 = WIDTH;
        if (y2 > HEIGHT)
            y2 = HEIGHT;

        // Choose a color deterministically by class id
        int cid = res->det[i].cls_id;
        double r = ((cid * 37) % 255) / 255.0;
        double g = ((cid * 67) % 255) / 255.0;
        double b = ((cid * 97) % 255) / 255.0;
        cairo_set_source_rgb(cr, r, g, b);

        // Draw rectangle
        cairo_rectangle(cr, x1 + 0.5, y1 + 0.5, (x2 - x1), (y2 - y1));
        cairo_stroke(cr);

        // Compose label text "name score"
        const char *name = yolo11_c_label(cid);
        char cap[128];
        snprintf(cap, sizeof(cap), "%s %.2f", name ? name : "obj", res->det[i].score);

        cairo_text_extents_t ext;
        cairo_select_font_face(cr, "Sans", CAIRO_FONT_SLANT_NORMAL, CAIRO_FONT_WEIGHT_BOLD);
        cairo_set_font_size(cr, 16);
        cairo_text_extents(cr, cap, &ext);

        double bx = x1;
        double by = (y1 - ext.height - 6) < 0 ? (y1 + 4) : (y1 - ext.height - 6);
        double bw = ext.width + 8;
        double bh = ext.height + 6;

        // Background box
        cairo_set_source_rgba(cr, 0, 0, 0, 0.6);
        cairo_rectangle(cr, bx, by, bw, bh);
        cairo_fill(cr);

        // Text
        cairo_set_source_rgb(cr, 1, 1, 1);
        cairo_move_to(cr, bx + 4, by + bh - 4);
        cairo_show_text(cr, cap);
    }

    cairo_surface_flush(surface);
    cairo_destroy(cr);
    cairo_surface_destroy(surface);
}

// default camera configuration
CameraConfig g_camcfg[MAX_CAMERAS] = {
    {0, "/dev/video0", "171.244.142.74", 5001, {"30G123", "001", "Alice", "105.1", "20.1", "45km/h"}},
    {1, "/dev/video1", "171.244.142.74", 5002, {"30G124", "002", "Bob", "105.2", "20.2", "50km/h"}},
    {2, "/dev/video2", "171.244.142.74", 5003, {"30G125", "003", "Carl", "105.3", "20.3", "55km/h"}},
    {3, "/dev/video3", "171.244.142.74", 5004, {"30G126", "004", "VnetCam", "105.4", "20.4", "60km/h"}}};

// Utility function: write log
void write_log(const char *tag, const char *fmt, ...)
{
    // Prepare log directory
    const char *log_dir = LOG_DIR;
    mkdir(log_dir, 0777); // create dir if not exists

    // Get current date
    time_t now = time(NULL);
    struct tm *t = localtime(&now);
    char date_str[16];
    strftime(date_str, sizeof(date_str), "%Y%m%d", t);

    // Construct log file path
    char log_path[256];
    snprintf(log_path, sizeof(log_path), "%s/camera_service_%s.log", log_dir, date_str);

    // Format message content
    char detail[512];
    va_list args;
    va_start(args, fmt);
    vsnprintf(detail, sizeof(detail), fmt, args);
    va_end(args);

    if (LOG_ENABLE == 1)
    {
        FILE *log = fopen(log_path, "a");
        if (!log)
            return;

        char time_str[64];
        strftime(time_str, sizeof(time_str), "%Y-%m-%d %H:%M:%S", t);

        if (sysinfo(&sys_info) != 0)
        {
            fclose(log);
            return;
        }

        FILE *meminfo = fopen("/proc/meminfo", "r");
        unsigned long available_ram = 0;
        if (meminfo)
        {
            char line[256];
            while (fgets(line, sizeof(line), meminfo))
            {
                if (sscanf(line, "MemAvailable: %lu kB", &available_ram))
                    break;
            }
            fclose(meminfo);
        }

        FILE *status = fopen("/proc/self/status", "r");
        unsigned long rss_kb = 0;
        if (status)
        {
            char line[256];
            while (fgets(line, sizeof(line), status))
            {
                if (sscanf(line, "VmRSS: %lu kB", &rss_kb) == 1)
                    break;
            }
            fclose(status);
        }

        // Parse /proc/self/smaps for heap/anon/lib usage
        unsigned long heap_kb = 0, anon_kb = 0;
        size_t rss_by_lib[6] = {0};
        const char *keywords[] = {"libgst", "libgobject", "libglib", "libmpp", "libgstmpp", "videoconvert"};
        FILE *fp = fopen("/proc/self/smaps", "r");
        if (fp)
        {
            char line[512];
            int current_lib = -1, is_heap = 0, is_anon = 0;
            while (fgets(line, sizeof(line), fp))
            {
                if (strstr(line, "[heap]"))
                    is_heap = 1;
                else if (strstr(line, "[anon]") || strstr(line, "anon"))
                    is_anon = 1;
                for (int i = 0; i < 6; ++i)
                {
                    if (strstr(line, keywords[i]))
                    {
                        current_lib = i;
                        break;
                    }
                }

                if (strstr(line, "Rss:"))
                {
                    int rss = 0;
                    sscanf(line, "Rss: %d kB", &rss);
                    if (is_heap)
                        heap_kb += rss;
                    if (is_anon)
                        anon_kb += rss;
                    if (current_lib >= 0)
                        rss_by_lib[current_lib] += rss;

                    is_heap = is_anon = current_lib = -1;
                }
            }
            fclose(fp);
        }

        fprintf(log,
                "%s\t%s\tUptime: %6lds\t%s\tRAM: %7luKB\tVmRSS: %7luKB\theap: %7luKB\tlibgst: %luKB\tlibmpp: %luKB\t%s\n",
                FW_VER,
                time_str,
                sys_info.uptime - g_time_camtask_start,
                tag,
                available_ram,
                rss_kb,
                heap_kb,
                // anon_kb,
                rss_by_lib[0], // libgst
                rss_by_lib[3], // libmpp
                detail);
        fclose(log);
    }

    if (PRINT_ENABLE == 1)
        printf("%s\n", detail);
}
void log_memory_smaps_grouped(int cam_index)
{
    FILE *fp = fopen("/proc/self/smaps", "r");
    if (!fp)
        return;
    const char *keywords[] = {
        "libmpp",
        "libgstmpp",
        "videoconvert",
        "libgst",
        "libgobject",
        "libglib",
        "libmpp",
        "libgstmpp"};
    const int keyword_count = sizeof(keywords) / sizeof(keywords[0]);
    size_t rss_totals[keyword_count];
    memset(rss_totals, 0, sizeof(rss_totals));

    char line[512];
    int current_lib = -1;

    while (fgets(line, sizeof(line), fp))
    {
        for (int i = 0; i < keyword_count; ++i)
        {
            if (strstr(line, keywords[i]))
            {
                current_lib = i;
                break;
            }
        }

        if (current_lib >= 0 && strstr(line, "Rss:"))
        {
            int rss_kb = 0;
            sscanf(line, "Rss: %d kB", &rss_kb);
            rss_totals[current_lib] += rss_kb;
            current_lib = -1;
        }
    }

    fclose(fp);

    for (int i = 0; i < keyword_count; ++i)
    {
        write_log(TAG_NOTIFICATION, "camera_thread %d: RSS[%s] = %zu kB",
                  cam_index, keywords[i], rss_totals[i]);
    }
}
// Utility function: check rss memory usage
int check_rss_kb(unsigned long rss_threshold_kb)
{
    FILE *file = fopen("/proc/self/status", "r");
    if (!file)
        return -1;

    char line[256];
    unsigned long rss_kb = 0;

    while (fgets(line, sizeof(line), file))
    {
        if (sscanf(line, "VmRSS: %lu kB", &rss_kb) == 1)
            break;
    }

    fclose(file);

    if (rss_kb > rss_threshold_kb)
    {
        return 1; // RSS is too high
    }
    else
        return 0;
}
// Function to write status file
int write_status_file(const char *status)
{
    int fd = open(CAM_SERVICE_STATUS_FILE, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0)
    {
        // perror("write_status_file: open failed");
        return -1;
    }

    if (flock(fd, LOCK_EX) < 0)
    {
        // perror("write_status_file: flock failed");
        close(fd);
        return -2;
    }

    int rt = 0;
    size_t len = strlen(status);
    if (write(fd, status, len) != (ssize_t)len)
    {
        // perror("write_status_file: write failed");
        rt = -3;
    }

    flock(fd, LOCK_UN);
    close(fd);
    return rt;
}
// Function to set OOM score adjustment
void set_oom_score_adj(int score)
{
    FILE *fp = fopen("/proc/self/oom_score_adj", "w");
    if (fp)
    {
        fprintf(fp, "%d", score);
        fclose(fp);
    }
    else
    {
        perror("oom_score_adj");
    }
}
// Function to increase file descriptor limit
void increase_fd_limit(rlim_t new_limit)
{
    struct rlimit limit;

    // Get current limits
    if (getrlimit(RLIMIT_NOFILE, &limit) != 0)
    {
        write_log(TAG_ERROR, "getrlimit failed");
        return;
    }

    write_log(TAG_NOTIFICATION, "Current limits: soft = %ld, hard = %ld", limit.rlim_cur, limit.rlim_max);

    // Update limits if lower than requested
    if (limit.rlim_cur < new_limit || limit.rlim_max < new_limit)
    {
        limit.rlim_cur = new_limit;
        limit.rlim_max = new_limit;

        if (setrlimit(RLIMIT_NOFILE, &limit) != 0)
        {
            write_log(TAG_ERROR, "setrlimit failed");
        }
        else
        {
            write_log(TAG_NOTIFICATION, "Updated limits: soft = %ld, hard = %ld", limit.rlim_cur, limit.rlim_max);
        }
    }
    else
    {
        write_log(TAG_NOTIFICATION, "FD limits already meet or exceed requested value: %ld", new_limit);
    }
}
// Function to clean up the lock file
void cleanup_lock_file()
{
    if (lock_fd != -1)
    {
        close(lock_fd);
        unlink("/tmp/cameratasks.lock");
    }
}
// Signal handler for SIGINT and SIGTERM
void signal_handler(int signum)
{
    write_log(TAG_NOTIFICATION, "main: Received termination signal %d. Cleaning up and exiting...", signum);
    exit_flag = 1; // Set the exit flag to terminate threads and loops
}
// Utility function: cleanup old log files (keep for LOG_KEEP_DAYS)
void cleanup_old_logs(const char *log_dir, int keep_days)
{
    DIR *dir = opendir(log_dir);
    if (!dir)
    {
        write_log(TAG_ERROR, "cleanup_old_logs: Failed to open log directory: %s", log_dir);
        return;
    }

    struct dirent *entry;
    time_t now = time(NULL);

    // Regex to match log file names: camera_service_YYYYMMDD.log
    regex_t regex;
    regcomp(&regex, "^camera_service_[0-9]{8}\\.log$", REG_EXTENDED);

    while ((entry = readdir(dir)) != NULL)
    {
        if (regexec(&regex, entry->d_name, 0, NULL, 0) == 0)
        {
            // Extract date from filename
            char date_str[9] = {0};
            strncpy(date_str, entry->d_name + 15, 8); // "camera_service_" is 15 chars, then 8 for date

            struct tm file_tm = {0};
            if (sscanf(date_str, "%4d%2d%2d", &file_tm.tm_year, &file_tm.tm_mon, &file_tm.tm_mday) == 3)
            {
                file_tm.tm_year -= 1900;
                file_tm.tm_mon -= 1;
                time_t file_time = mktime(&file_tm);
                if (file_time != -1)
                {
                    double age_days = difftime(now, file_time) / (60 * 60 * 24);
                    if (age_days > keep_days)
                    {
                        char full_path[512];
                        snprintf(full_path, sizeof(full_path), "%s/%s", log_dir, entry->d_name);
                        write_log(TAG_NOTIFICATION, "Removing old log file: %s", full_path);
                        remove(full_path);
                    }
                }
            }
        }
    }
    regfree(&regex);
    closedir(dir);
}

void sigchld_handler(int signo)
{
    int status;
    pid_t pid;
    // Reap all children
    while ((pid = waitpid(-1, &status, WNOHANG)) > 0)
    {
        if (WIFSIGNALED(status))
        {
            int sig = WTERMSIG(status);
            write_log(TAG_WARNING, "Child %d killed by signal %d\n", pid, sig);
            if (sig == SIGKILL)
            {
                // Possibly OOM killer
                gst_deinit();
                cleanup_lock_file();                      // Clean up the lock file
                cleanup_old_logs(LOG_DIR, LOG_KEEP_DAYS); // Clean up old logs
                write_status_file("STOPPED");
                exit(EXIT_FAILURE);
            }
        }
        else if (WIFEXITED(status))
        {
        }
    }
}
// Function to draw overlay on video frames
void draw_overlay(guint8 *data, int stride, DisplayInfo *info)
{
    cairo_surface_t *surface = cairo_image_surface_create_for_data(
        data, CAIRO_FORMAT_RGB24, WIDTH, HEIGHT, stride);
    cairo_t *cr = cairo_create(surface);

    cairo_select_font_face(cr, "Sans", CAIRO_FONT_SLANT_NORMAL, CAIRO_FONT_WEIGHT_NORMAL);
    cairo_set_font_size(cr, 20);

    // Compose text lines
    time_t now = time(NULL);
    struct tm *t = localtime(&now);
    char line1[256], line2[256];
    snprintf(line1, sizeof(line1), "%s %s %s %s",
             info->LicensePlate, info->LicenseNum, info->Name, info->Speed);
    snprintf(line2, sizeof(line2), "%s %s %04d-%02d-%02d %02d:%02d:%02d",
             info->Latitude, info->Longitude,
             t->tm_year + 1900, t->tm_mon + 1, t->tm_mday,
             t->tm_hour, t->tm_min, t->tm_sec);

    cairo_text_extents_t ext1, ext2;
    cairo_text_extents(cr, line1, &ext1);
    cairo_text_extents(cr, line2, &ext2);

    double max_width = (ext1.width > ext2.width) ? ext1.width : ext2.width;
    double total_height = ext1.height + ext2.height + 10;

    double padding = 10;
    double x = 10;
    double y = 30;

    // Draw semi-transparent black background box
    cairo_set_source_rgba(cr, 0.0, 0.0, 0.0, 0.6); // Black with 60% opacity
    cairo_rectangle(cr, x - padding / 2, y - ext1.height - padding / 2,
                    max_width + padding, total_height + padding);
    cairo_fill(cr);

    // Draw text in white
    cairo_set_source_rgb(cr, 1.0, 1.0, 1.0);
    cairo_move_to(cr, x, y);
    cairo_show_text(cr, line1);
    cairo_move_to(cr, x, y + ext1.height + 10);
    cairo_show_text(cr, line2);

    cairo_surface_flush(surface);
    cairo_destroy(cr);
    cairo_surface_destroy(surface);
}
// Utility function: get available SD card space in KB
long get_available_sd_space_kb(const char *mount_point)
{
    struct statvfs stat;

    if (statvfs(mount_point, &stat) != 0)
    {
        // statvfs failed (maybe mount point is invalid or SD card not mounted)
        return -1;
    }

    unsigned long block_size = stat.f_frsize;
    unsigned long available_blocks = stat.f_bavail;

    unsigned long long available_bytes = (unsigned long long)block_size * available_blocks;

    return (long)(available_bytes / 1024); // Convert to KB
}
// Utility function: cleanup video list files
void cleanup_video_list_files(const char *list_dir)
{
    DIR *listdir = opendir(list_dir);
    if (!listdir)
    {
        write_log(TAG_ERROR, "cleanup_video_list_files: Failed to open %s", list_dir);
        return;
    }
    struct dirent *entry;
    while ((entry = readdir(listdir)) != NULL)
    {
        if (!strstr(entry->d_name, ".list"))
            continue;

        char list_path[512];
        snprintf(list_path, sizeof(list_path), "%s/%s", list_dir, entry->d_name);

        int list_fd = open(list_path, O_RDWR);
        if (list_fd >= 0)
        {
            flock(list_fd, LOCK_EX);

            FILE *old = fdopen(dup(list_fd), "r");
            if (old)
            {
                char tmp_path[512];
                snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", list_path);

                FILE *newf = fopen(tmp_path, "w");
                if (newf)
                {
                    char line[512];
                    while (fgets(line, sizeof(line), old))
                    {
                        // Remove trailing newline
                        line[strcspn(line, "\r\n")] = 0;
                        // Check if file exists (absolute or relative path)
                        if (access(line, F_OK) == 0)
                            fprintf(newf, "%s\n", line);
                        else
                            write_log(TAG_WARNING, "cleanup_video_list_files: Removed stale entry from %s: %s", list_path, line);
                    }
                    fclose(newf);
                    rename(tmp_path, list_path);
                }
                fclose(old);
            }
            flock(list_fd, LOCK_UN);
            close(list_fd);
        }
    }
    closedir(listdir);
}
// Utility function: delete videos older than specified days
void delete_videos_older_than_days(const char *video_dir, const char *list_dir, int days)
{
    // Only execute between 00:00 AM and 4:59 AM
    time_t now = time(NULL);
    struct tm *local = localtime(&now);
    if (local->tm_hour >= 5)
    {
        write_log(TAG_NOTIFICATION, "delete_videos_older_than_days: Skipped (current time not between 00:00-04:59 AM)");
        return;
    }

    // cleanup_video_list_files(VIDEO_LIST_DIR);
    DIR *dir = opendir(video_dir);
    if (!dir)
    {
        write_log(TAG_ERROR, "delete_videos_older_than_days: Failed to open %s", video_dir);
        return;
    }

    struct dirent *entry;
    // 1. Delete old video files and update list files
    write_log(TAG_NOTIFICATION, "Checking for old videos ...");
    while ((entry = readdir(dir)) != NULL)
    {
        if (!strstr(entry->d_name, ".mp4"))
            continue;

        // Check filename format: CamX_YYYYMMDDhhmmss.mp4
        const char *underscore = strchr(entry->d_name, '_');
        if (!underscore || strlen(underscore + 1) < 14)
            continue;

        char date_str[9];
        strncpy(date_str, underscore + 1, 8); // YYYYMMDD
        date_str[8] = '\0';

        struct tm file_tm = {0};
        if (sscanf(date_str, "%4d%2d%2d", &file_tm.tm_year, &file_tm.tm_mon, &file_tm.tm_mday) != 3)
            continue;
        file_tm.tm_year -= 1900;
        file_tm.tm_mon -= 1;

        time_t file_time = mktime(&file_tm);
        if (file_time == -1)
            continue;

        double age_days = difftime(now, file_time) / (60 * 60 * 24);
        if (age_days > days)
        {
            // Build full path
            char full_path[512];
            snprintf(full_path, sizeof(full_path), "%s/%s", video_dir, entry->d_name);

            // Delete the video file
            if (remove(full_path) == 0)
            {
                write_log(TAG_NOTIFICATION, "Deleted old video: %s", full_path);

                // Update the related list file
                char list_path[512];
                snprintf(list_path, sizeof(list_path), "%s/%s.list", list_dir, date_str);

                int list_fd = open(list_path, O_RDWR | O_CREAT, 0644);
                if (list_fd >= 0)
                {
                    flock(list_fd, LOCK_EX);

                    FILE *old = fdopen(dup(list_fd), "r");
                    if (old)
                    {
                        char tmp_path[512];
                        snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", list_path);

                        FILE *newf = fopen(tmp_path, "w");
                        if (newf)
                        {
                            char line[512];
                            while (fgets(line, sizeof(line), old))
                            {
                                // Remove trailing newline
                                line[strcspn(line, "\r\n")] = 0;
                                if (strcmp(line, full_path) != 0 && strcmp(line, entry->d_name) != 0)
                                    fprintf(newf, "%s\n", line);
                            }
                            fclose(newf);
                            rename(tmp_path, list_path);
                        }
                        fclose(old);
                    }
                    flock(list_fd, LOCK_UN);
                    close(list_fd);
                }
            }
            else
            {
                write_log(TAG_ERROR, "Failed to delete old video: %s", full_path);
            }
        }
    }
    closedir(dir);

    // 2. Delete old list files
    DIR *listdir = opendir(list_dir);
    if (!listdir)
    {
        write_log(TAG_ERROR, "delete_videos_older_than_days: Failed to open %s", list_dir);
        return;
    }
    while ((entry = readdir(listdir)) != NULL)
    {
        if (!strstr(entry->d_name, ".list"))
            continue;

        // Extract date from list file name: YYYYMMDD.list
        char date_str[9] = {0};
        strncpy(date_str, entry->d_name, 8);
        date_str[8] = '\0';

        struct tm file_tm = {0};
        if (sscanf(date_str, "%4d%2d%2d", &file_tm.tm_year, &file_tm.tm_mon, &file_tm.tm_mday) != 3)
            continue;
        file_tm.tm_year -= 1900;
        file_tm.tm_mon -= 1;

        time_t file_time = mktime(&file_tm);
        if (file_time == -1)
            continue;

        double age_days = difftime(now, file_time) / (60 * 60 * 24);
        char list_path[512];
        snprintf(list_path, sizeof(list_path), "%s/%s", list_dir, entry->d_name);

        if (age_days > days)
        {
            // Delete old list file
            write_log(TAG_NOTIFICATION, "Deleted old video list: %s", list_path);
            remove(list_path);
            continue;
        }

        // // Clean up missing video entries in list file
        // int list_fd = open(list_path, O_RDWR);
        // if (list_fd >= 0)
        // {
        //     flock(list_fd, LOCK_EX);

        //     FILE *old = fdopen(dup(list_fd), "r");
        //     if (old)
        //     {
        //         char tmp_path[512];
        //         snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", list_path);

        //         FILE *newf = fopen(tmp_path, "w");
        //         if (newf)
        //         {
        //             char line[512];
        //             while (fgets(line, sizeof(line), old))
        //             {
        //                 // Remove trailing newline
        //                 line[strcspn(line, "\r\n")] = 0;
        //                 // Check if file exists (absolute or relative path)
        //                 if (access(line, F_OK) == 0)
        //                     fprintf(newf, "%s\n", line);
        //                 else
        //                     write_log(TAG_WARNING, "Removed stale entry from %s: %s", list_path, line);
        //             }
        //             fclose(newf);
        //             rename(tmp_path, list_path);
        //         }
        //         fclose(old);
        //     }
        //     flock(list_fd, LOCK_UN);
        //     close(list_fd);
        // }
    }
    closedir(listdir);
}
// Utility function: compare file modification times for sorting
int compare_mtime(const void *a, const void *b)
{
    time_t t1 = ((FileEntry *)a)->mtime;
    time_t t2 = ((FileEntry *)b)->mtime;
    return (t1 > t2) - (t1 < t2); // Same as: return (int)(t1 - t2); but safe from overflow
}
// Utility function: delete the oldest files in the directory
int delete_oldest_video_files_and_update_lists(const char *video_dir, const char *list_dir)
{
    pthread_mutex_lock(&video_delete_mutex); // Prevent concurrent deletion
    // cleanup video list files first
    cleanup_video_list_files(VIDEO_LIST_DIR);

    DIR *dir = opendir(video_dir);
    if (!dir)
    {
        pthread_mutex_unlock(&video_delete_mutex);
        return -1;
    }

    FileEntry *entries = malloc(sizeof(FileEntry) * MAX_RECORD_FILES);
    int count = 0;
    struct dirent *entry;
    while ((entry = readdir(dir)) && count < MAX_RECORD_FILES)
    {
        if (!strstr(entry->d_name, ".mp4"))
            continue;

        snprintf(entries[count].path, sizeof(entries[count].path), "%s/%s", video_dir, entry->d_name);

        // Use filename for sorting: CamX_YYYYMMDDHHMMSS.mp4
        // Extract YYYYMMDDHHMMSS as a number for comparison
        const char *basename = strrchr(entries[count].path, '/');
        if (!basename)
            basename = entries[count].path;
        else
            basename++;

        const char *ts = strchr(basename, '_');
        if (ts && strlen(ts) >= 15) // _YYYYMMDDHHMMSS.mp4
        {
            char datetime[15] = {0};
            strncpy(datetime, ts + 1, 14);          // YYYYMMDDHHMMSS
            entries[count].mtime = atoll(datetime); // Use as a sortable key
        }
        else
        {
            // fallback to stat mtime if name is not valid
            struct stat st;
            if (stat(entries[count].path, &st) == 0)
                entries[count].mtime = st.st_mtime;
            else
                entries[count].mtime = 0;
        }
        count++;
    }
    closedir(dir);

    if (count == 0)
    {
        free(entries);
        pthread_mutex_unlock(&video_delete_mutex);
        return -2;
    }

    // Sort by filename-based datetime (oldest first)
    qsort(entries, count, sizeof(FileEntry), compare_mtime);

    long required_kb = REQUIRED_SD_STORAGE_KB;
    long available_kb = get_available_sd_space_kb(SD_MOUNT_POINT);
    int deleted = 0;
    int i = 0;

    // Always delete the oldest file first, keep deleting until enough space
    while (i < count && available_kb < required_kb + RESERVED_SD_STORAGE_KB)
    {
        const char *full_path = entries[i].path;
        write_log(TAG_NOTIFICATION, "Deleting oldest video file: %s", full_path);

        if (remove(full_path) == 0)
        {
            deleted++;
            // Remove from daily list file as before
            const char *basename = strrchr(full_path, '/');
            if (!basename)
                basename = full_path;
            else
                basename++;

            const char *ts = strchr(basename, '_');
            if (ts && strlen(ts) >= 9)
            {
                char date_str[9]; // YYYYMMDD
                strncpy(date_str, ts + 1, 8);
                date_str[8] = '\0';

                char list_path[512];
                snprintf(list_path, sizeof(list_path), "%s/%s.list", list_dir, date_str);

                // Lock the list file before updating
                int list_fd = open(list_path, O_RDWR | O_CREAT, 0644);
                if (list_fd >= 0)
                {
                    flock(list_fd, LOCK_EX);

                    FILE *old = fdopen(dup(list_fd), "r");
                    if (old)
                    {
                        char tmp_path[512];
                        snprintf(tmp_path, sizeof(tmp_path), "%s.tmp", list_path);

                        FILE *newf = fopen(tmp_path, "w");
                        if (newf)
                        {
                            char line[512];
                            while (fgets(line, sizeof(line), old))
                            {
                                if (strstr(line, full_path) == NULL)
                                {
                                    fputs(line, newf);
                                }
                            }
                            fclose(newf);
                            rename(tmp_path, list_path);
                        }
                        fclose(old);
                    }
                    flock(list_fd, LOCK_UN);
                    close(list_fd);
                }
            }
        }
        i++;
        available_kb = get_available_sd_space_kb(SD_MOUNT_POINT);
    }

    free(entries);
    pthread_mutex_unlock(&video_delete_mutex);

    if (available_kb >= required_kb)
        return 0;
    else
        return -3;
}
// Utility function: append video filename to daily list
void append_video_to_daily_list(const char *video_path)
{
    // Ensure video_list folder exists
    mkdir(VIDEO_LIST_DIR, 0777);

    // Extract date from filename (format: Cam0_YYYYMMDDHHMMSS.mp4)
    const char *basename = strrchr(video_path, '/');
    if (!basename)
        basename = video_path;
    else
        basename++; // skip leading slash

    const char *ts = strchr(basename, '_');
    if (!ts || strlen(ts) < 9)
        return;

    char date_str[9]; // YYYYMMDD + null
    strncpy(date_str, ts + 1, 8);
    date_str[8] = '\0';

    // Build path: VIDEO_LIST_DIR/YYYYMMDD.list
    char list_path[512];
    snprintf(list_path, sizeof(list_path), "%s/%s.list", VIDEO_LIST_DIR, date_str);

    // Append video filename to the list
    FILE *file = fopen(list_path, "a");
    if (file)
    {
        fprintf(file, "%s\n", video_path);
        fclose(file);
    }
    else
    {
        write_log(TAG_ERROR, "append_video_to_daily_list: Failed to open %s", list_path);
    }
}

// Utility function: check SD card availability and space
int check_SD()
{
    struct statvfs stat;

    // 1. Check if SD card mount point exists
    if (access(SD_MOUNT_POINT, F_OK) != 0)
    {
        // Try to create the mount point directory
        if (mkdir(SD_MOUNT_POINT, 0777) != 0 && errno != EEXIST)
        {
            write_log(TAG_ERROR, "check_SD: Failed to create mount point %s", SD_MOUNT_POINT);
            return -1;
        }
    }

    // 2. Check if SD card is mounted by trying statvfs
    if (statvfs(SD_MOUNT_POINT, &stat) != 0)
    {
        // Not mounted, try to mount
        if (mount("/dev/mmcblk1p1", SD_MOUNT_POINT, "vfat", MS_NOATIME, "") != 0)
        {
            write_log(TAG_ERROR, "check_SD: Failed to mount SD card at %s", SD_MOUNT_POINT);
            return -1;
        }
        // Try statvfs again after mounting
        if (statvfs(SD_MOUNT_POINT, &stat) != 0)
        {
            write_log(TAG_ERROR, "check_SD: statvfs failed after mounting at %s", SD_MOUNT_POINT);
            return -1;
        }
        write_log(TAG_NOTIFICATION, "check_SD: SD card mounted at %s", SD_MOUNT_POINT);
    }

    // 3. Ensure savedvideo folder exists
    if (access(SAVED_VIDEO_DIR, F_OK) != 0)
    {
        if (mkdir(SAVED_VIDEO_DIR, 0777) != 0 && errno != EEXIST)
        {
            write_log(TAG_ERROR, "check_SD: Failed to create directory %s", SAVED_VIDEO_DIR);
            return -2;
        }
    }

    // 4. Check available space
    uint64_t available_bytes = (uint64_t)stat.f_bavail * stat.f_frsize;
    uint64_t required_bytes = (uint64_t)REQUIRED_SD_STORAGE_KB * 1024;

    if (available_bytes < required_bytes)
    {
        write_log(TAG_ERROR, "check_SD: Not enough space on SD card (available: %lu KB, required: %lu KB)", available_bytes / 1024, REQUIRED_SD_STORAGE_KB);
        return -4;
    }

    // All checks passed
    return 0;
}
// Utility function: generate filenames
static void generate_filename(char *buf, size_t len, int cam_index, time_t start_time)
{
    struct tm start_tm = *localtime(&start_time);
    char start_str[32];
    strftime(start_str, sizeof(start_str), "%Y%m%d%H%M%S", &start_tm);
    snprintf(buf, len, "%s/Cam%d_%s.mp4", SAVED_VIDEO_DIR, cam_index, start_str);
}
// Utility function: check RAM
int check_available_ram(unsigned long required_ram_KB)
{
    FILE *file = fopen("/proc/meminfo", "r");
    if (!file)
    {
        return -1; // Return -1 in case of error opening file
    }

    char line[256];
    unsigned long available_ram = 0;

    // Parse /proc/meminfo for available RAM
    while (fgets(line, sizeof(line), file))
    {
        if (sscanf(line, "MemAvailable: %lu kB", &available_ram))
        {
            break; // We found the available RAM, no need to keep reading
        }
    }
    fclose(file);

    // Check if available RAM is smaller than the required amount
    if (available_ram < required_ram_KB)
    {
        write_log(TAG_ERROR, "check_available_ram: Not enough RAM available (%lu kB < %lu kB required)", available_ram, required_ram_KB);
        return 0; // Return 0 if available RAM is smaller than the required amount
    }

    return 1; // Return 1 if available RAM is sufficient
}
// Function to flush the encoder
void flush_encoder(GstElement *pipeline)
{
    GstElement *enc = gst_bin_get_by_name(GST_BIN(pipeline), "mpph264enc");
    if (!enc)
        return;

    GstPad *pad = gst_element_get_static_pad(enc, "sink");
    if (!pad)
    {
        gst_object_unref(enc);
        return;
    }

    // write_log(TAG_NOTIFICATION, "Flushing encoder...");
    gst_pad_send_event(pad, gst_event_new_flush_start());
    gst_pad_send_event(pad, gst_event_new_flush_stop(TRUE));

    gst_object_unref(pad);
    gst_object_unref(enc);
}
// Function to safely pause the pipeline
int pause_pipeline_safely(GstElement *pipeline, GstClockTime timeout_ns, CameraConfig *cfg)
{
    if (!pipeline)
        return -1;

    // Request state change
    GstStateChangeReturn result = gst_element_set_state(pipeline, GST_STATE_PAUSED);
    if (result == GST_STATE_CHANGE_FAILURE)
    {
        // write_log(TAG_ERROR, "Camera%d: Failed to initiate state change to PAUSED", cfg->cam_index);
        return -2;
    }

    // Wait for state change to complete
    GstState current, pending;
    result = gst_element_get_state(pipeline, &current, &pending, timeout_ns);

    if (result == GST_STATE_CHANGE_SUCCESS || current == GST_STATE_PAUSED)
    {
        // write_log(TAG_NOTIFICATION, "Camera%d: Pipeline successfully paused", cfg->cam_index);
        return 0;
    }
    else
    {
        // write_log(TAG_ERROR, "Camera%d: Pipeline failed to reach PAUSED (result: %d, current: %d, pending: %d)",
        //   cfg->cam_index, result, current, pending);
        return -3;
    }
}
// Function to safely pause the pipeline
int Null_pipeline_safely(GstElement *pipeline, GstClockTime timeout_ns, CameraConfig *cfg)
{
    if (!pipeline)
        return -1;

    // Request state change
    GstStateChangeReturn result = gst_element_set_state(pipeline, GST_STATE_NULL);
    if (result == GST_STATE_CHANGE_FAILURE)
    {
        // write_log(TAG_ERROR, "Camera%d: Failed to initiate state change to NULL", cfg->cam_index);
        return -2;
    }

    // Wait for state change to complete
    GstState current, pending;
    result = gst_element_get_state(pipeline, &current, &pending, GST_SECOND * 5);

    if (result == GST_STATE_CHANGE_SUCCESS || current == GST_STATE_NULL)
    {
        // write_log(TAG_NOTIFICATION, "Camera%d: Pipeline successfully paused", cfg->cam_index);
        return 0;
    }
    else
    {
        // write_log(TAG_ERROR, "Camera%d: Pipeline failed to reach PAUSED (result: %d, current: %d, pending: %d)",
        //   cfg->cam_index, result, current, pending);
        return -3;
    }
}
// Build pipelines
static GstElement *build_capture_pipeline(const char *device)
{
    gchar *desc = g_strdup_printf(
        "v4l2src device=%s ! "
        "video/x-raw,format=NV12,width=1920,height=1080,framerate=15/1 ! "
        "videoscale ! video/x-raw,width=%d,height=%d,framerate=15/1 ! "
        "videoconvert ! video/x-raw,format=BGRx ! "
        "appsink name=sink max-buffers=1 drop=true",
        device, WIDTH, HEIGHT);
    GstElement *pipeline = gst_parse_launch(desc, NULL);
    g_free(desc);
    return pipeline;
}
// Build streaming pipeline
static GstElement *build_stream_pipeline(const char *ip, int port)
{
    gchar *desc = g_strdup_printf(
        "appsrc name=stream_src is-live=true format=time block=true do-timestamp=false max-bytes=%d ! "
        "video/x-raw,format=BGRx,width=%d,height=%d,framerate=15/1 ! "
        "videoconvert ! video/x-raw,format=NV12 ! "
        "queue leaky=downstream max-size-buffers=2 ! "
        "mpph264enc bps=500000 ! "
        "h264parse disable-passthrough=true ! "
        "rtph264pay config-interval=1 pt=96 ! "
        "udpsink name=udpsink0 host=%s port=%d",
        4 * WIDTH * HEIGHT * 5, // 4 bytes per pixel, 5 frames
        WIDTH, HEIGHT, ip, port);
    GstElement *pipeline = gst_parse_launch(desc, NULL);
    g_free(desc);
    return pipeline;
}
// Build recording pipeline
GstElement *build_record_pipeline(char *loc)
{
    gchar *desc = g_strdup_printf(
        "appsrc name=recsrc is-live=true format=time block=true do-timestamp=false max-bytes=%d ! "
        "video/x-raw,format=BGRx,width=%d,height=%d,framerate=15/1 ! "
        "videoconvert ! video/x-raw,format=NV12 ! "
        "queue leaky=downstream max-size-buffers=2 ! "
        "mpph264enc bps=200000 ! "
        "h264parse disable-passthrough=true ! "
        "splitmuxsink name=splitmuxsink0 location=%s max-size-time=%ld",
        4 * WIDTH * HEIGHT * 5,
        WIDTH, HEIGHT, loc, VIDEO_DURATION * GST_SECOND);

    GstElement *pipeline = gst_parse_launch(desc, NULL);
    g_free(desc);

    if (!pipeline)
    {
        write_log(TAG_ERROR, "Failed to create recording pipeline for camera");
        return NULL;
    }

    return pipeline;
}
// Finalize pipeline
static void finalize_pipeline(GstElement *pipeline, GstElement *src, CameraConfig *cfg)
{
    if (src)
        gst_app_src_end_of_stream(GST_APP_SRC(src));
    if (pipeline)
    {
        GstBus *bus = gst_element_get_bus(pipeline);
        if (bus)
        {
            GstMessage *msg = gst_bus_timed_pop_filtered(bus, 10 * GST_SECOND, GST_MESSAGE_EOS);
            if (msg)
            {
                switch (GST_MESSAGE_TYPE(msg))
                {
                case GST_MESSAGE_EOS:
                    write_log(TAG_NOTIFICATION, "camera_thread %d: EOS received from stream pipeline", cfg->cam_index);
                    break;
                case GST_MESSAGE_ERROR:
                {
                    GError *err = NULL;
                    gchar *dbg = NULL;
                    gst_message_parse_error(msg, &err, &dbg);
                    write_log(TAG_ERROR, "camera_thread %d: stream pipeline ERROR: %s (debug: %s)", cfg->cam_index, err->message, dbg ? dbg : "none");
                    g_error_free(err);
                    g_free(dbg);
                    break;
                }
                default:
                    write_log(TAG_WARNING, "camera_thread %d: Unexpected message type: %d", cfg->cam_index, GST_MESSAGE_TYPE(msg));
                    break;
                }
                gst_message_unref(msg);
            }
            else
            {
                write_log(TAG_WARNING, "camera_thread %d: stream pipeline did not receive EOS or ERROR message within 10 seconds", cfg->cam_index);
            }
        }

        gst_object_unref(bus);
        flush_encoder(pipeline);
        gst_element_set_state(pipeline, GST_STATE_NULL);
        gst_object_unref(pipeline);
    }
    if (src)
        gst_object_unref(src);

    pipeline = NULL;
    src = NULL;
}
void finalize_recording_pipeline(CameraConfig *cfg, int timeout_ns)
{
    if (cfg->record_src)
    {
        write_log(TAG_NOTIFICATION, "camera_thread %d: Sending EOS to recording appsrc", cfg->cam_index);
        GstFlowReturn eos_ret = gst_app_src_end_of_stream(GST_APP_SRC(cfg->record_src));
        if (eos_ret != GST_FLOW_OK)
        {
            write_log(TAG_ERROR, "camera_thread %d: Failed to send EOS to recording appsrc (ret=%d)", cfg->cam_index, eos_ret);
        }
        gst_object_unref(cfg->record_src);
        cfg->record_src = NULL;
    }

    if (cfg->record_pipeline)
    {
        GstBus *bus = gst_element_get_bus(cfg->record_pipeline);
        if (bus)
        {
            // Allow to finalize for up to 10 seconds
            GstMessage *msg = gst_bus_timed_pop_filtered(bus, 10 * GST_SECOND,
                                                         GST_MESSAGE_EOS | GST_MESSAGE_ERROR);

            if (msg)
            {
                switch (GST_MESSAGE_TYPE(msg))
                {
                case GST_MESSAGE_EOS:
                    write_log(TAG_NOTIFICATION, "camera_thread %d: EOS received from recording pipeline", cfg->cam_index);
                    break;
                case GST_MESSAGE_ERROR:
                {
                    GError *err = NULL;
                    gchar *dbg = NULL;
                    gst_message_parse_error(msg, &err, &dbg);
                    write_log(TAG_ERROR, "camera_thread %d: recording pipeline ERROR: %s (debug: %s)", cfg->cam_index, err->message, dbg ? dbg : "none");
                    g_error_free(err);
                    g_free(dbg);
                    break;
                }
                default:
                    write_log(TAG_WARNING, "camera_thread %d: Unexpected message type: %d", cfg->cam_index, GST_MESSAGE_TYPE(msg));
                    break;
                }
                gst_message_unref(msg);
            }
            else
            {
                write_log(TAG_WARNING, "camera_thread %d: recording pipeline did not receive EOS or ERROR message within 10 seconds", cfg->cam_index);
            }

            gst_object_unref(bus);
        }

        // write_log(TAG_NOTIFICATION, "Setting pipeline to NULL");
        GstStateChangeReturn ret = gst_element_set_state(cfg->record_pipeline, GST_STATE_NULL);
        if (ret != GST_STATE_CHANGE_SUCCESS)
        {
            write_log(TAG_WARNING, "camera_thread %d: Recording pipeline did not return GST_STATE_NULL immediately", cfg->cam_index);
        }

        // Confirm NULL state
        GstState current, pending;
        ret = gst_element_get_state(cfg->record_pipeline, &current, &pending, timeout_ns);
        if (ret != GST_STATE_CHANGE_SUCCESS || current != GST_STATE_NULL)
        {
            write_log(TAG_ERROR, "camera_thread %d: Recording pipeline failed to transition to NULL (current: %d, pending: %d)", cfg->cam_index, current, pending);
        }

        gst_object_unref(cfg->record_pipeline);
        cfg->record_pipeline = NULL;
    }
}
// Push a frame to an appsrc
static void push_frame_to_src(GstElement *src, GstBuffer *buf, unsigned long long frame_num)
{
    if (!src || !buf)
        return;

    GstClockTime now = gst_clock_get_time(gst_element_get_clock(src));
    GstBuffer *copy = gst_buffer_copy(buf);
    // write_log(TAG_NOTIFICATION, "gst_buffer_copy at frame %d, buffer=%p", frame_num, copy);

    // Set PTS, DTS, and duration for the buffer
    GstClockTime base_time = gst_element_get_base_time(src);
    GST_BUFFER_PTS(copy) = now - base_time;
    GST_BUFFER_DTS(copy) = now;
    GST_BUFFER_DURATION(copy) = gst_util_uint64_scale_int(1, GST_SECOND, 15); // Assuming 15 FPS

    GstFlowReturn ret;
    g_signal_emit_by_name(src, "push-buffer", copy, &ret);
    // write_log(TAG_NOTIFICATION, "push-buffer at frame %d, buffer=%p ret=%d", frame_num, copy, ret);

    if (ret != GST_FLOW_OK)
    {
        write_log(TAG_ERROR, "Failed to push buffer to appsrc: %d", ret);
    }
    gst_buffer_unref(copy);
    // write_log(TAG_NOTIFICATION, "gst_buffer_unref at frame %d, buffer=%p", frame_num, copy);
}
int write_camera_config_file(const CameraConfig *cfg)
{
    if (!cfg)
        return -3;

    char filename[64];
    snprintf(filename, sizeof(filename), "/root/cam_config_%d.txt", cfg->cam_index);

    FILE *file = fopen(filename, "w");
    if (!file)
    {
        write_log(TAG_ERROR, "write_camera_config_file: Failed to open %s for writing", filename);
        return -1;
    }

    int fd = fileno(file);
    if (flock(fd, LOCK_EX) != 0)
    {
        write_log(TAG_ERROR, "write_camera_config_file: Failed to lock %s", filename);
        fclose(file);
        return -2;
    }

    fprintf(file,
            "cam_index:%d\tudp_ip:%s\tport:%d\tst_en:%d\tvideo:%s\tpb_en:%d\n",
            cfg->cam_index,
            cfg->udp_ip ? cfg->udp_ip : "none",
            cfg->udp_port,
            cfg->streaming_enabled,
            cfg->video_name,
            cfg->playback_enabled);

    fflush(file);
    flock(fd, LOCK_UN);
    fclose(file);

    write_log(TAG_NOTIFICATION, "write_camera_config_file: Wrote config for cam_index:%d", cfg->cam_index);
    return 0;
}
// Utility function: read camera configuration
int read_camera_config(CameraConfig *cfg, CameraConfig *update_cfg)
{
    char filename[64];
    snprintf(filename, sizeof(filename), "/root/cam_config_%d.txt", cfg->cam_index);

    FILE *file = fopen(filename, "r");
    if (!file)
    {
        // write_log(TAG_WARNING, "read_camera_config: Failed to open %s for reading", filename);
        // File does not exist or can't be opened: set default config
        update_cfg->cam_index = cfg->cam_index;
        update_cfg->udp_ip = strdup("171.244.142.74");
        update_cfg->udp_port = 5001 + cfg->cam_index;
        update_cfg->streaming_enabled = 1;
        strcpy(update_cfg->video_name, "none");
        update_cfg->playback_enabled = 0;
        // write_log(TAG_WARNING, "read_camera_config: Using default config for cam_index %d", cfg->cam_index);
        return -1;
    }

    int fd = fileno(file);
    if (flock(fd, LOCK_SH) != 0)
    {
        fclose(file);
        // write_log(TAG_ERROR, "read_camera_config: Failed to lock config file %s", filename);
        // Set default config on lock error
        update_cfg->cam_index = cfg->cam_index;
        update_cfg->udp_ip = strdup("171.244.142.74");
        update_cfg->udp_port = 5001 + cfg->cam_index;
        update_cfg->streaming_enabled = 1;
        strcpy(update_cfg->video_name, "none");
        update_cfg->playback_enabled = 0;
        // write_log(TAG_WARNING, "read_camera_config: Using default config for cam_index %d", cfg->cam_index);
        return -2;
    }

    char line[256] = {0};
    if (fgets(line, sizeof(line), file))
    {
        int tmp_cam_index = 0, tmp_udp_port = 0, tmp_stream_enable = 0, tmp_playback_enable = 0;
        char tmp_udp_ip[64] = {0};
        char tmp_videoname[128] = {0};

        // Parse config line
        sscanf(line, "cam_index:%d\tudp_ip:%63s\tport:%d\tst_en:%d\tvideo:%127s\tpb_en:%d",
               &tmp_cam_index, tmp_udp_ip, &tmp_udp_port, &tmp_stream_enable, tmp_videoname, &tmp_playback_enable);

        update_cfg->cam_index = tmp_cam_index;
        update_cfg->udp_ip = strdup(tmp_udp_ip);
        update_cfg->udp_port = tmp_udp_port;
        update_cfg->streaming_enabled = tmp_stream_enable;
        strcpy(update_cfg->video_name, tmp_videoname);
        update_cfg->playback_enabled = tmp_playback_enable;
    }
    else
    {
        // If file is empty or can't read, set default config
        update_cfg->cam_index = cfg->cam_index;
        update_cfg->udp_ip = strdup("171.244.142.74");
        update_cfg->udp_port = 5001 + cfg->cam_index;
        update_cfg->streaming_enabled = 1;
        strcpy(update_cfg->video_name, "none");
        update_cfg->playback_enabled = 0;
        // write_log(TAG_WARNING, "read_camera_config: Config file empty, using default for cam_index %d", cfg->cam_index);
    }

    flock(fd, LOCK_UN);
    fclose(file);
    return 0;
}
void playback_and_stream_controller(CameraConfig *cfg, CameraConfig *update_cfg)
{
    // process every 15 frames ~ 1 second
    if (cfg->frame_count % 15 != 0)
        return;

    // Read the updated camera configuration
    read_camera_config(cfg, update_cfg);

    // If playback is enabled, pause the stream and handle playback
    if (update_cfg->playback_enabled == 1)
    {
        write_log(TAG_NOTIFICATION, "camera_thread %d: PLAYBACK config: ip: %s port: %d st_en: %d video: %s pb_en: %d",
                  update_cfg->cam_index,
                  update_cfg->udp_ip,
                  update_cfg->udp_port,
                  update_cfg->streaming_enabled,
                  update_cfg->video_name,
                  update_cfg->playback_enabled);

        // set the playback_enabled flag back to 0 in the config file
        update_cfg->playback_enabled = 0;
        write_camera_config_file(update_cfg);

        // Check if the video file exists
        char video_full_path[256];
        snprintf(video_full_path, sizeof(video_full_path), "%s/%s", SAVED_VIDEO_DIR, update_cfg->video_name);
        if (access(video_full_path, F_OK) != 0)
        {
            write_log(TAG_WARNING, "camera_thread %d: Playback file not found: %s", update_cfg->cam_index, video_full_path);
            return;
        }
        write_log(TAG_NOTIFICATION, "camera_thread %d: Playback file found: %s", update_cfg->cam_index, video_full_path);

        // Pause the stream pipeline
        gst_element_set_state(cfg->stream_pipeline, GST_STATE_PAUSED);
        write_log(TAG_NOTIFICATION, "camera_thread %d: PAUSE stream for PLAYBACK", cfg->cam_index);
        flush_encoder(cfg->stream_pipeline);
        cfg->streaming_active = FALSE;

        // Create a playback pipeline
        cfg->udp_ip = strdup(update_cfg->udp_ip);
        cfg->udp_port = update_cfg->udp_port;
        gchar *playback_pipeline_str = g_strdup_printf(
            "filesrc location=%s ! "
            "qtdemux ! h264parse ! "
            "rtph264pay config-interval=1 pt=96 ! "
            "udpsink host=%s port=%d",
            video_full_path, cfg->udp_ip, cfg->udp_port);
        GError *err = NULL;
        cfg->playback_pipeline = gst_parse_launch(playback_pipeline_str, NULL);
        g_free(playback_pipeline_str);
        if (!cfg->playback_pipeline || err)
        {
            write_log(TAG_ERROR, "Failed to create playback pipeline: %s", err ? err->message : "unknown");
            if (err)
                g_error_free(err);
        }
        else
        {
            GstBus *bus = gst_element_get_bus(cfg->playback_pipeline);
            gst_element_set_state(cfg->playback_pipeline, GST_STATE_PLAYING);

            // wait for EOS or ERROR message
            GstMessage *msg = gst_bus_timed_pop_filtered(bus, GST_CLOCK_TIME_NONE,
                                                         GST_MESSAGE_EOS | GST_MESSAGE_ERROR);
            if (msg)
                gst_message_unref(msg);

            // After playback is complete, set the playback pipeline to NULL
            gst_element_set_state(cfg->playback_pipeline, GST_STATE_NULL);
            gst_object_unref(cfg->playback_pipeline);
            gst_object_unref(bus);
            write_log(TAG_NOTIFICATION, "camera_thread %d: Playback finished", cfg->cam_index);

            // Resume live stream
            gst_element_set_state(cfg->stream_pipeline, GST_STATE_PLAYING);
            cfg->streaming_active = TRUE;
            write_log(TAG_NOTIFICATION, "camera_thread %d: Resumed live stream", cfg->cam_index);
        }
    }
    else
    {
        // If streaming is enabled, check if we need to update the stream settings
        if (update_cfg->streaming_enabled == 1 && (!cfg->streaming_active || strcmp(cfg->udp_ip, update_cfg->udp_ip) != 0 || cfg->udp_port != update_cfg->udp_port))
        {
            gst_element_set_state(cfg->stream_pipeline, GST_STATE_PAUSED);
            write_log(TAG_NOTIFICATION, "camera_thread %d: PAUSE stream for UPDATE", cfg->cam_index);

            cfg->udp_ip = strdup(update_cfg->udp_ip);
            cfg->udp_port = update_cfg->udp_port;

            g_object_set(cfg->udpsink, "port", cfg->udp_port, NULL);
            g_object_set(cfg->udpsink, "host", cfg->udp_ip, NULL);
            write_log(TAG_NOTIFICATION, "camera_thread %d: update ip=%s and port=%d", cfg->cam_index, cfg->udp_ip, cfg->udp_port);

            gst_element_set_state(cfg->stream_pipeline, GST_STATE_PLAYING);
            write_log(TAG_NOTIFICATION, "camera_thread %d: stream_status = 1 RESUME stream", cfg->cam_index);
            cfg->streaming_active = TRUE;
        }
        // If streaming is disabled, pause the stream if it is currently active
        else if (update_cfg->streaming_enabled == 0 && cfg->streaming_active)
        {
            cfg->streaming_enabled = 0;
            write_log(TAG_NOTIFICATION, "camera_thread %d: stream_status = 0 PAUSE stream", cfg->cam_index);
            gst_element_set_state(cfg->stream_pipeline, GST_STATE_PAUSED);
            flush_encoder(cfg->stream_pipeline);
            cfg->streaming_active = FALSE;
        }
    }
}

// Called automatically by splitmuxsink every time a new segment is started
static gchar *format_location_callback(GstElement *splitmux,
                                       guint fragment_id,
                                       gpointer user_data)
{
    CameraConfig *cfg = (CameraConfig *)user_data;

    // Generate a new filename with current time
    char filename[512];
    time_t now = time(NULL);
    generate_filename(filename, sizeof(filename), cfg->cam_index, now);

    // Log the filename and add to list
    append_video_to_daily_list(filename);
    write_log(TAG_NOTIFICATION, "camera_thread %d: Creating new recording file: %s", cfg->cam_index, filename);

    // Log the number of open file descriptors
    DIR *d = opendir("/proc/self/fd");
    int fd_count = 0;
    if (d)
    {
        while (readdir(d))
            fd_count++;
        closedir(d);
    }

    if (fd_count > MAX_OPEN_FDS)
    {
        write_log(TAG_ERROR, "camera_thread %d: Too many open file descriptors: %d. CameraTask Exits!", cfg->cam_index, fd_count);
        exit_flag = 1;
    }
    else
    {
        write_log(TAG_NOTIFICATION, "camera_thread %d: Open file descriptors: %d", cfg->cam_index, fd_count);
    }

    // Log available SD storage
    long sd_storage = get_available_sd_space_kb(SD_MOUNT_POINT);
    write_log(TAG_NOTIFICATION, "camera_thread %d: Available SD storage: %ld KB", cfg->cam_index, sd_storage);

    return g_strdup(filename); // GStreamer will free it later
}

// Function to handle recording control
void recording_controler(CameraConfig *cfg)
{
    int rt = check_SD();
    // SD is not enough space
    if (rt == -4)
    {
        // stop recording if it is active
        if (cfg->recording_active == TRUE)
        {
            write_log(TAG_WARNING, "camera_thread %d: Not enough space on SD card. STOP recording", cfg->cam_index);
            finalize_recording_pipeline(cfg, 100000);
            cfg->recording_active = FALSE;
        }
        write_log(TAG_NOTIFICATION, "camera_thread %d: Delete oldest video files and update video list", cfg->cam_index);

        // Make some space on SD card by deleting old video files
        int ret = delete_oldest_video_files_and_update_lists(SAVED_VIDEO_DIR, VIDEO_LIST_DIR);
        if (ret == 0)
        {
            // Successfully deleted old video files and updated lists
        }
        else if (ret == -1)
        {
            write_log(TAG_ERROR, "camera_thread %d: Failed to open folder to delete video files", cfg->cam_index);
        }
        else if (ret == -2)
        {
            write_log(TAG_ERROR, "camera_thread %d: No video files to delete", cfg->cam_index);
        }
        else if (ret == -3)
        {
            write_log(TAG_ERROR, "camera_thread %d: Still not enough SD space after deletion", cfg->cam_index);
        }
    }
    else if (rt < 0 && cfg->recording_active == TRUE)
    {
        write_log(TAG_ERROR, "camera_thread %d: SD card problem: %d. STOP recording.", cfg->cam_index, rt);
        finalize_recording_pipeline(cfg, 100000);
        cfg->recording_active = FALSE;
    }
    // SD card is available and has enough space
    else if (rt == 0)
    {
        // Start recording if recording is not active
        if (!cfg->recording_active)
        {
            // create a new filename based on current time
            char filename[512];
            time_t now = time(NULL);
            generate_filename(filename, sizeof(filename), cfg->cam_index, now);
            // append_video_to_daily_list(filename);

            // Build the recording pipeline
            cfg->record_pipeline = build_record_pipeline(filename);
            cfg->record_src = gst_bin_get_by_name(GST_BIN(cfg->record_pipeline), "recsrc");

            // Set the caps for the appsrc in the recording pipeline
            GstCaps *caps = gst_caps_new_simple("video/x-raw",
                                                "format", G_TYPE_STRING, "BGRx",
                                                "width", G_TYPE_INT, WIDTH,
                                                "height", G_TYPE_INT, HEIGHT,
                                                "framerate", GST_TYPE_FRACTION, 15, 1, NULL);
            gst_app_src_set_caps(GST_APP_SRC(cfg->record_src), caps);
            gst_caps_unref(caps);
            cfg->splitmuxsink = gst_bin_get_by_name(GST_BIN(cfg->record_pipeline), "splitmuxsink0");
            g_signal_connect(cfg->splitmuxsink, "format-location", G_CALLBACK(format_location_callback), cfg);

            if (!cfg->record_pipeline || !cfg->record_src || !cfg->splitmuxsink)
            {
                write_log(TAG_ERROR, "Failed to build recording pipeline for camera %d", cfg->cam_index);
                return;
            }
            else
            {
                write_log(TAG_NOTIFICATION, "camera_thread %d: New recording pipeline built successfully", cfg->cam_index);
                gst_element_set_state(cfg->record_pipeline, GST_STATE_PLAYING);
                cfg->recording_start_time = now;
                cfg->recording_active = TRUE;
                write_log(TAG_NOTIFICATION, "camera_thread %d: New recording pipeline PLAYING", cfg->cam_index);

                // // Log the number of open file descriptors
                // DIR *d = opendir("/proc/self/fd");
                // int fd_count = 0;
                // if (d)
                // {
                //     while (readdir(d))
                //         fd_count++;
                //     closedir(d);
                // }
                // write_log(TAG_NOTIFICATION, "camera_thread %d: Open file descriptors: %d", cfg->cam_index, fd_count);
            }
        }
        // Check if recording needs to be splited to new file
        else if (cfg->recording_active && (time(NULL) - cfg->recording_start_time >= VIDEO_DURATION))
        {
            // Reset the recording timer
            cfg->recording_start_time = time(NULL);
        }
    }
}
void wait_for_camera_devices()
{
    const char *devices[] = {"/dev/video0", "/dev/video1", "/dev/video2", "/dev/video3"};
    int all_found = 0;
    while (!all_found)
    {
        all_found = 1;
        for (int i = 0; i < 4; i++)
        {
            if (access(devices[i], F_OK) != 0)
            {
                all_found = 0;
                break;
            }
        }
        if (!all_found)
        {
            write_log(TAG_NOTIFICATION, "Waiting for camera devices...");
            sleep(5);
        }
    }
}
// per Camera live stream & recording & playback thread function
void *camera_thread(void *arg)
{
    CameraConfig *cfg = (CameraConfig *)arg;
    write_log(TAG_NOTIFICATION, "camera_thread %d: ip:%s port:%d", cfg->cam_index, cfg->udp_ip, cfg->udp_port);
    // Build the capture pipeline
    cfg->capture_pipeline = build_capture_pipeline(cfg->device);
    cfg->appsink = gst_bin_get_by_name(GST_BIN(cfg->capture_pipeline), "sink");
    if (!cfg->capture_pipeline || !cfg->appsink)
    {
        write_log(TAG_ERROR, "Failed to initialize capture pipeline for camera %d", cfg->cam_index);
        return NULL;
    }
    // Build the stream pipeline
    cfg->stream_pipeline = build_stream_pipeline(cfg->udp_ip, cfg->udp_port);
    cfg->stream_src = gst_bin_get_by_name(GST_BIN(cfg->stream_pipeline), "stream_src");
    GstCaps *caps = gst_caps_new_simple("video/x-raw",
                                        "format", G_TYPE_STRING, "BGRx",
                                        "width", G_TYPE_INT, WIDTH,
                                        "height", G_TYPE_INT, HEIGHT,
                                        "framerate", GST_TYPE_FRACTION, 15, 1, NULL);
    gst_app_src_set_caps(GST_APP_SRC(cfg->stream_src), caps);
    gst_caps_unref(caps);
    caps = NULL;
    cfg->udpsink = gst_bin_get_by_name(GST_BIN(cfg->stream_pipeline), "udpsink0");
    if (!cfg->stream_pipeline || !cfg->stream_src || !cfg->udpsink)
    {
        write_log(TAG_ERROR, "Failed to initialize stream pipeline for camera %d", cfg->cam_index);
        return NULL;
    }
    cfg->streaming_active = TRUE;

    // Recording pipeline initialization
    cfg->record_pipeline = NULL;
    cfg->record_src = NULL;
    cfg->recording_active = FALSE;
    cfg->recording_start_time = 0;

    // Set capture pipeline and stream pipeline to PLAYING state
    gst_element_set_state(cfg->capture_pipeline, GST_STATE_PLAYING);
    gst_element_set_state(cfg->stream_pipeline, GST_STATE_PLAYING);

    GstSample *sample;
    GstBuffer *buffer;
    GstBuffer *writable;
    cfg->frame_count = 0;

    // Initialize AI for selected camera
    if (cfg->cam_index == DETECT_CAM_INDEX)
    {
        if (yolo11_c_global_init() == 0)
        {
            ai_handle_t handle = NULL;
            int ai_rt = yolo11_c_init(AI_MODEL_PATH, &handle);
            if (ai_rt == 0)
            {
                cfg->ai = handle;
                write_log(TAG_NOTIFICATION, "camera_thread %d: AI initialized", cfg->cam_index);
            }
            else
            {
                cfg->ai = NULL;
                write_log(TAG_ERROR, "camera_thread %d: AI init failed (%d)", cfg->cam_index, ai_rt);
            }
        }
        else
        {
            write_log(TAG_ERROR, "camera_thread %d: AI global init failed", cfg->cam_index);
        }
    }

    // Process every frame
    while (!exit_flag)
    {
        // Check RAM availability
        if (check_available_ram(REQUIRED_RAM_KB) == 0)
        {
            write_log(TAG_ERROR, "camera_thread %d: RAM is LOW. Exiting...", cfg->cam_index);
            exit_flag = 1;
            break;
        }

        // Recording Control Logic
        recording_controler(cfg);
        // Streaming and Playback Control Logic
        CameraConfig update_cfg;
        playback_and_stream_controller(cfg, &update_cfg);
        // Process video frames
        sample = gst_app_sink_pull_sample(GST_APP_SINK(cfg->appsink));
        if (!sample)
        {
            write_log(TAG_ERROR, "camera_thread %d: gst_app_sink_pull_sample returned NULL, sleeping", cfg->cam_index);
            usleep(60000); // Sleep 100ms to avoid busy loop
            break;
        }

        buffer = gst_sample_get_buffer(sample);
        if (!buffer)
        {
            write_log(TAG_ERROR, "camera_thread %d: gst_sample_get_buffer returned NULL", cfg->cam_index);
            gst_sample_unref(sample);
            continue;
        }

        writable = gst_buffer_make_writable(gst_buffer_ref(buffer));
        if (writable)
        {
            GstMapInfo map;
            if (gst_buffer_map(writable, &map, GST_MAP_WRITE))
            {
                // AI inference and overlay for selected camera only
                if (cfg->cam_index == DETECT_CAM_INDEX && cfg->ai)
                {
                    // Limit inference FPS
                    static unsigned long long last_infer_frame = 0;
                    if (cfg->frame_count == 0 || (cfg->frame_count - last_infer_frame) >= (15 / (AI_DETECTION_FPS > 0 ? AI_DETECTION_FPS : 1)))
                    {
                        last_infer_frame = cfg->frame_count;

                        // Convert BGRx -> RGB packed for AI
                        unsigned char *rgb = (unsigned char *)malloc(WIDTH * HEIGHT * 3);
                        if (rgb)
                        {
                            for (int y = 0; y < HEIGHT; ++y)
                            {
                                unsigned char *row = map.data + y * (WIDTH * 4);
                                for (int x = 0; x < WIDTH; ++x)
                                {
                                    unsigned char b = row[x * 4 + 0];
                                    unsigned char g = row[x * 4 + 1];
                                    unsigned char r = row[x * 4 + 2];
                                    int idx = (y * WIDTH + x) * 3;
                                    rgb[idx + 0] = r;
                                    rgb[idx + 1] = g;
                                    rgb[idx + 2] = b;
                                }
                            }

                            ai_result_list_t res;
                            memset(&res, 0, sizeof(res));
                            int rt = yolo11_c_infer(cfg->ai, rgb, WIDTH, HEIGHT, &res);
                            if (rt == 0)
                            {
                                // Draw detections and write JSON
                                draw_ai_results(map.data, WIDTH * 4, &res);
                                write_ai_json_file(cfg->cam_index, &res);
                            }
                            free(rgb);
                        }
                    }
                }

                // Draw custom overlay (plates etc.) on the frame
                draw_overlay(map.data, WIDTH * 4, &cfg->display_info);
                gst_buffer_unmap(writable, &map);
                cfg->frame_count++;

                // Push buffer to recording pipeline
                if (cfg->recording_active)
                {
                    push_frame_to_src(cfg->record_src, writable, cfg->frame_count);
                }

                // Push buffer to streaming pipeline
                if (cfg->streaming_active)
                {
                    push_frame_to_src(cfg->stream_src, writable, cfg->frame_count);
                }
            }
            gst_buffer_unref(writable);
        }
        else
        {
            write_log(TAG_ERROR, "camera_thread %d: Failed to make buffer writable", cfg->cam_index);
        }
        gst_sample_unref(sample);
    }

    // Cleanup
    write_log(TAG_NOTIFICATION, "camera_thread %d: Cleaning up...", cfg->cam_index);
    gst_element_set_state(cfg->stream_pipeline, GST_STATE_PLAYING); // Push all remaining buffers
    finalize_pipeline(cfg->stream_pipeline, cfg->stream_src, cfg);  // Flush and finalize streaming pipeline
    finalize_recording_pipeline(cfg, 100000);                       // Finalize recording pipeline
    gst_element_set_state(cfg->capture_pipeline, GST_STATE_NULL);
    gst_object_unref(cfg->appsink);
    gst_object_unref(cfg->capture_pipeline);

    if (cfg->cam_index == DETECT_CAM_INDEX)
    {
        if (cfg->ai)
        {
            yolo11_c_deinit(cfg->ai);
            cfg->ai = NULL;
        }
        yolo11_c_global_deinit();
    }

    return NULL;
}

int main(int argc, char *argv[])
{
    // Direct stdout and stderr to log files
    if (PRINT_ENABLE == 0)
    {
        freopen("/root/camera_service_stdout.log", "w", stdout);
        freopen("/root/camera_service_stderr.log", "w", stderr);
    }
    // Update system uptime
    if (sysinfo(&sys_info) == 0)
        g_time_camtask_start = sys_info.uptime;

    // Initialize camera configurations
    wait_for_camera_devices();
    // Create a lock file to prevent multiple instances
    lock_fd = open("/tmp/cameratasks.lock", O_CREAT | O_EXCL, 0644);
    if (lock_fd == -1)
    {
        write_log(TAG_ERROR, "main: Another instance of CameraTasks is already running");
        return 1; // Exit if another instance is running
    }
    // Set OOM score adjustment
    set_oom_score_adj(500);
    write_log(TAG_NOTIFICATION, "main: set_oom_score_adj to 500");
    // Increase file descriptor limit
    increase_fd_limit(65536);
    int rt = write_status_file("RUNNING");
    if (rt != 0)
    {
        write_log(TAG_ERROR, "main: Failed to write status file, error code: %d", rt);
    }
    write_log(TAG_NOTIFICATION, "main: status file update: RUNNING");

    // Set up signal handlers for termination signals
    signal(SIGINT, signal_handler);   // Ctrl+C
    signal(SIGTERM, signal_handler);  // Termination (e.g., from pkill)
    signal(SIGQUIT, signal_handler);  // Quit (e.g., kill -3)
    signal(SIGHUP, signal_handler);   // Hangup (e.g., terminal closed)
    signal(SIGCHLD, sigchld_handler); // Handle child process termination OOM

    delete_videos_older_than_days(SAVED_VIDEO_DIR, VIDEO_LIST_DIR, VIDEO_KEEP_DAYS);
    write_log(TAG_NOTIFICATION, "main: CameraTasks Start!");
    // Limit videoconvert threads globally (must be set before pipeline creation)
    setenv("GST_VIDEOCONVERT_MAX_THREADS", "1", 1);
    gst_init(&argc, &argv);

    /*******************************************/
    /* Init AI Thread */
    /*******************************************/

    long sd_storage = get_available_sd_space_kb(SD_MOUNT_POINT);
    write_log(TAG_NOTIFICATION, "main: Available SD storage: %ld KB", sd_storage);

    if (check_rss_kb(RSS_THRESHOLD_KB) == 1)
    {
        write_log(TAG_ERROR, "main: RSS is too HIGH. CameraTasks Exit!");
        exit_flag = 1;
    }
    else if (check_available_ram(REQUIRED_RAM_KB) == 0)
    {
        write_log(TAG_ERROR, "main: Insufficient RAM. CameraTasks Exit!");
        exit_flag = 1;
    }
    else
    {
        pthread_t threads[MAX_CAMERAS];
        int thread_started[MAX_CAMERAS] = {0};
        for (int i = 0; i < MAX_CAMERAS; ++i)
        {
            int rc = pthread_create(&threads[i], NULL, camera_thread, &g_camcfg[i]);
            if (rc != 0)
            {
                write_log(TAG_ERROR, "Failed to create thread for camera %d", i);
                break;
            }
            thread_started[i] = 1;
            sleep(1);
        }
        for (int i = 0; i < MAX_CAMERAS; ++i)
        {
            if (thread_started[i])
                pthread_join(threads[i], NULL);
        }
    }

    /*******************************************/
    /* Deinit AI Thread */
    /*******************************************/

    gst_deinit();
    cleanup_lock_file();                      // Clean up the lock file
    cleanup_old_logs(LOG_DIR, LOG_KEEP_DAYS); // Clean up old logs
    write_status_file("STOPPED");

    if (exit_flag)
    {
        write_log(TAG_NOTIFICATION, "main: status file update: STOPPED");
        write_log(TAG_NOTIFICATION, "main: CameraTasks Exit!\n");
    }
    else
    {
        write_log(TAG_ERROR, "main: CameraTasks encountered an error and exited unexpectedly!");
        return -1;
    }

    return 0;
}

/******************************************************************************************************
 * End of File
 ******************************************************************************************************/