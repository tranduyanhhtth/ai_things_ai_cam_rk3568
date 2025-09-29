// Camera service with multi-camera capture, UDP streaming, recording, and YOLO11 inference.
// Derived from user's Camera_Tasks design and integrated with RKNN YOLO11 example in this repo.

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
#include <sys/file.h>
#include <sys/resource.h>
#include <ctype.h>
#include <regex.h>
#include <sys/wait.h>
#include <stdarg.h>
#include <errno.h>

// RKNN YOLO11 includes
#include "yolo11.h"
#include "image_utils.h"
#include "image_drawing.h"
#include "file_utils.h"

#define FW_VER "CAM-4.0"
#define LOG_ENABLE 1
#define PRINT_ENABLE 0
#define VIDEO_DURATION 180
#define REQUIRED_RAM_KB 400000
#define REQUIRED_SD_STORAGE_KB 300000
#define RESERVED_SD_STORAGE_KB 1000000
#define RSS_THRESHOLD_KB 800000
#define MAX_RECORD_FILES 7680
#define MAX_OPEN_FDS 950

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
#define VIDEO_KEEP_DAYS 5
#define LOG_KEEP_DAYS 36

#define TAG_WARNING "WN"
#define TAG_ERROR "ERR"
#define TAG_NOTIFICATION "N"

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
    char video_name[128];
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
    unsigned long long frame_count;
    // RKNN per-camera context
    rknn_app_context_t rknn_app_ctx;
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
static const char *g_model_path = NULL;

// default camera configuration (4 streams)
CameraConfig g_camcfg[MAX_CAMERAS] = {
    {0, (char *)"/dev/video0", (char *)"171.244.142.74", 5001, {"30G123", "001", "Alice", "105.1", "20.1", "45km/h"}},
    {1, (char *)"/dev/video1", (char *)"171.244.142.74", 5002, {"30G124", "002", "Bob", "105.2", "20.2", "50km/h"}},
    {2, (char *)"/dev/video2", (char *)"171.244.142.74", 5003, {"30G125", "003", "Charlie", "105.3", "20.3", "55km/h"}},
    {3, (char *)"/dev/video3", (char *)"171.244.142.74", 5004, {"30G126", "004", "David", "105.4", "20.4", "60km/h"}}};

// Logging helper
static void write_log(const char *tag, const char *fmt, ...)
{
    const char *log_dir = LOG_DIR;
    mkdir(log_dir, 0777);

    time_t now = time(NULL);
    struct tm *t = localtime(&now);
    char date_str[16];
    strftime(date_str, sizeof(date_str), "%Y%m%d", t);

    char log_path[256];
    snprintf(log_path, sizeof(log_path), "%s/camera_service_%s.log", log_dir, date_str);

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
        fprintf(log, "%s\t%s\tUptime: %6lds\t%s\tRAM: %7luKB\tVmRSS: %7luKB\t%s\n",
                FW_VER, time_str, sys_info.uptime - g_time_camtask_start, tag, available_ram, rss_kb, detail);
        fclose(log);
    }
    if (PRINT_ENABLE == 1)
        printf("%s\n", detail);
}

static int check_rss_kb(unsigned long rss_threshold_kb)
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
    return (rss_kb > rss_threshold_kb) ? 1 : 0;
}

static int write_status_file(const char *status)
{
    int fd = open(CAM_SERVICE_STATUS_FILE, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0)
        return -1;
    if (flock(fd, LOCK_EX) < 0)
    {
        close(fd);
        return -2;
    }
    int rt = 0;
    size_t len = strlen(status);
    if (write(fd, status, len) != (ssize_t)len)
        rt = -3;
    flock(fd, LOCK_UN);
    close(fd);
    return rt;
}

static void set_oom_score_adj(int score)
{
    FILE *fp = fopen("/proc/self/oom_score_adj", "w");
    if (fp)
    {
        fprintf(fp, "%d", score);
        fclose(fp);
    }
}

static void increase_fd_limit(rlim_t new_limit)
{
    struct rlimit limit;
    if (getrlimit(RLIMIT_NOFILE, &limit) != 0)
    {
        write_log(TAG_ERROR, "getrlimit failed");
        return;
    }
    if (limit.rlim_cur < new_limit || limit.rlim_max < new_limit)
    {
        limit.rlim_cur = new_limit;
        limit.rlim_max = new_limit;
        if (setrlimit(RLIMIT_NOFILE, &limit) != 0)
        {
            write_log(TAG_ERROR, "setrlimit failed");
        }
    }
}

static void cleanup_lock_file()
{
    if (lock_fd != -1)
    {
        close(lock_fd);
        unlink("/tmp/cameratasks.lock");
    }
}

static void signal_handler(int signum)
{
    write_log(TAG_NOTIFICATION, "main: Received signal %d", signum);
    exit_flag = 1;
}

static void sigchld_handler(int signo)
{
    int status;
    pid_t pid;
    while ((pid = waitpid(-1, &status, WNOHANG)) > 0)
    {
        if (WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL)
        {
            gst_deinit();
            cleanup_lock_file();
            write_status_file(STS_STOPPED);
            exit(EXIT_FAILURE);
        }
    }
}

static long get_available_sd_space_kb(const char *mount_point)
{
    struct statvfs stat;
    if (statvfs(mount_point, &stat) != 0)
        return -1;
    unsigned long long available_bytes = (unsigned long long)stat.f_frsize * stat.f_bavail;
    return (long)(available_bytes / 1024);
}

// Storage maintenance helpers (trimmed to essentials)
static void cleanup_video_list_files(const char *list_dir)
{
    DIR *listdir = opendir(list_dir);
    if (!listdir)
        return;
    struct dirent *entry;
    while ((entry = readdir(listdir)) != NULL)
    {
        if (!strstr(entry->d_name, ".list"))
            continue;
        char list_path[512];
        snprintf(list_path, sizeof(list_path), "%s/%s", list_dir, entry->d_name);
        int list_fd = open(list_path, O_RDWR);
        if (list_fd < 0)
            continue;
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
                    line[strcspn(line, "\r\n")] = 0;
                    if (access(line, F_OK) == 0)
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
    closedir(listdir);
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
            strncpy(date_str, entry->d_name + 15, 8); // "camera_service_" is 15 chars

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

void draw_overlay(guint8 *data, int stride, DisplayInfo *info)
{
    cairo_surface_t *surface = cairo_image_surface_create_for_data(
        data, CAIRO_FORMAT_RGB24, WIDTH, HEIGHT, stride);
    cairo_t *cr = cairo_create(surface);

    cairo_select_font_face(cr, "Sans", CAIRO_FONT_SLANT_NORMAL, CAIRO_FONT_WEIGHT_NORMAL);
    cairo_set_font_size(cr, 20);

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

    cairo_set_source_rgba(cr, 0.0, 0.0, 0.0, 0.6);
    cairo_rectangle(cr, x - padding / 2, y - ext1.height - padding / 2,
                    max_width + padding, total_height + padding);
    cairo_fill(cr);

    cairo_set_source_rgb(cr, 1.0, 1.0, 1.0);
    cairo_move_to(cr, x, y);
    cairo_show_text(cr, line1);
    cairo_move_to(cr, x, y + ext1.height + 10);
    cairo_show_text(cr, line2);

    cairo_surface_flush(surface);
    cairo_destroy(cr);
    cairo_surface_destroy(surface);
}

static int compare_mtime(const void *a, const void *b)
{
    time_t t1 = ((FileEntry *)a)->mtime;
    time_t t2 = ((FileEntry *)b)->mtime;
    return (t1 > t2) - (t1 < t2);
}

static int delete_oldest_video_files_and_update_lists(const char *video_dir, const char *list_dir)
{
    pthread_mutex_lock(&video_delete_mutex);
    cleanup_video_list_files(VIDEO_LIST_DIR);
    DIR *dir = opendir(video_dir);
    if (!dir)
    {
        pthread_mutex_unlock(&video_delete_mutex);
        return -1;
    }
    FileEntry *entries = (FileEntry *)malloc(sizeof(FileEntry) * MAX_RECORD_FILES);
    int count = 0;
    struct dirent *entry;
    while ((entry = readdir(dir)) && count < MAX_RECORD_FILES)
    {
        if (!strstr(entry->d_name, ".mp4"))
            continue;
        snprintf(entries[count].path, sizeof(entries[count].path), "%s/%s", video_dir, entry->d_name);
        const char *basename = strrchr(entries[count].path, '/');
        basename = basename ? basename + 1 : entries[count].path;
        const char *ts = strchr(basename, '_');
        if (ts && strlen(ts) >= 15)
        {
            char datetime[15] = {0};
            strncpy(datetime, ts + 1, 14);
            entries[count].mtime = atoll(datetime);
        }
        else
        {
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
    qsort(entries, count, sizeof(FileEntry), compare_mtime);

    long available_kb = get_available_sd_space_kb(SD_MOUNT_POINT);
    int i = 0;
    while (i < count && available_kb < REQUIRED_SD_STORAGE_KB + RESERVED_SD_STORAGE_KB)
    {
        const char *full_path = entries[i].path;
        remove(full_path);
        const char *basename = strrchr(full_path, '/');
        basename = basename ? basename + 1 : full_path;
        const char *ts = strchr(basename, '_');
        if (ts && strlen(ts) >= 9)
        {
            char date_str[9];
            strncpy(date_str, ts + 1, 8);
            date_str[8] = '\0';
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
                            if (strstr(line, full_path) == NULL)
                                fputs(line, newf);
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
        i++;
        available_kb = get_available_sd_space_kb(SD_MOUNT_POINT);
    }
    free(entries);
    pthread_mutex_unlock(&video_delete_mutex);
    return (available_kb >= REQUIRED_SD_STORAGE_KB) ? 0 : -3;
}

static void append_video_to_daily_list(const char *video_path)
{
    mkdir(VIDEO_LIST_DIR, 0777);
    const char *basename = strrchr(video_path, '/');
    basename = basename ? basename + 1 : video_path;
    const char *ts = strchr(basename, '_');
    if (!ts || strlen(ts) < 9)
        return;
    char date_str[9];
    strncpy(date_str, ts + 1, 8);
    date_str[8] = '\0';
    char list_path[512];
    snprintf(list_path, sizeof(list_path), "%s/%s.list", VIDEO_LIST_DIR, date_str);
    FILE *file = fopen(list_path, "a");
    if (file)
    {
        fprintf(file, "%s\n", video_path);
        fclose(file);
    }
}

static int check_SD()
{
    struct statvfs stat;
    if (access(SD_MOUNT_POINT, F_OK) != 0)
    {
        if (mkdir(SD_MOUNT_POINT, 0777) != 0 && errno != EEXIST)
            return -1;
    }
    if (statvfs(SD_MOUNT_POINT, &stat) != 0)
    {
        if (mount("/dev/mmcblk1p1", SD_MOUNT_POINT, "vfat", MS_NOATIME, "") != 0)
            return -1;
        if (statvfs(SD_MOUNT_POINT, &stat) != 0)
            return -1;
    }
    if (access(SAVED_VIDEO_DIR, F_OK) != 0)
    {
        if (mkdir(SAVED_VIDEO_DIR, 0777) != 0 && errno != EEXIST)
            return -2;
    }
    uint64_t available_bytes = (uint64_t)stat.f_bavail * stat.f_frsize;
    if (available_bytes < (uint64_t)REQUIRED_SD_STORAGE_KB * 1024)
        return -4;
    return 0;
}

static void generate_filename(char *buf, size_t len, int cam_index, time_t start_time)
{
    struct tm start_tm = *localtime(&start_time);
    char start_str[32];
    strftime(start_str, sizeof(start_str), "%Y%m%d%H%M%S", &start_tm);
    snprintf(buf, len, "%s/Cam%d_%s.mp4", SAVED_VIDEO_DIR, cam_index, start_str);
}

static int check_available_ram(unsigned long required_ram_KB)
{
    FILE *file = fopen("/proc/meminfo", "r");
    if (!file)
        return -1;
    char line[256];
    unsigned long available_ram = 0;
    while (fgets(line, sizeof(line), file))
    {
        if (sscanf(line, "MemAvailable: %lu kB", &available_ram))
            break;
    }
    fclose(file);
    return (available_ram < required_ram_KB) ? 0 : 1;
}

static void flush_encoder(GstElement *pipeline)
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

static GstElement *build_capture_pipeline(const char *device)
{
    gchar *desc = g_strdup_printf(
        "v4l2src device=%s ! video/x-raw,format=NV12,width=1920,height=1080,framerate=15/1 ! "
        "videoscale ! video/x-raw,width=%d,height=%d,framerate=15/1 ! "
        "videoconvert ! video/x-raw,format=BGRx ! appsink name=sink max-buffers=1 drop=true",
        device, WIDTH, HEIGHT);
    GstElement *pipeline = gst_parse_launch(desc, NULL);
    g_free(desc);
    return pipeline;
}

static GstElement *build_stream_pipeline(const char *ip, int port)
{
    gchar *desc = g_strdup_printf(
        "appsrc name=stream_src is-live=true format=time block=true do-timestamp=false max-bytes=%d ! "
        "video/x-raw,format=BGRx,width=%d,height=%d,framerate=15/1 ! videoconvert ! video/x-raw,format=NV12 ! "
        "queue leaky=downstream max-size-buffers=2 ! mpph264enc bps=500000 ! h264parse disable-passthrough=true ! "
        "rtph264pay config-interval=1 pt=96 ! udpsink name=udpsink0 host=%s port=%d",
        4 * WIDTH * HEIGHT * 5, WIDTH, HEIGHT, ip, port);
    GstElement *pipeline = gst_parse_launch(desc, NULL);
    g_free(desc);
    return pipeline;
}

static GstElement *build_record_pipeline(char *loc)
{
    gchar *desc = g_strdup_printf(
        "appsrc name=recsrc is-live=true format=time block=true do-timestamp=false max-bytes=%d ! "
        "video/x-raw,format=BGRx,width=%d,height=%d,framerate=15/1 ! videoconvert ! video/x-raw,format=NV12 ! "
        "queue leaky=downstream max-size-buffers=2 ! mpph264enc bps=200000 ! h264parse disable-passthrough=true ! "
        "splitmuxsink name=splitmuxsink0 location=%s max-size-time=%ld",
        4 * WIDTH * HEIGHT * 5, WIDTH, HEIGHT, loc, VIDEO_DURATION * GST_SECOND);
    GstElement *pipeline = gst_parse_launch(desc, NULL);
    g_free(desc);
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
            GstMessage *msg = gst_bus_timed_pop_filtered(bus, 10 * GST_SECOND,
                                                         GST_MESSAGE_EOS | GST_MESSAGE_ERROR);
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
            gst_object_unref(bus);
        }

        flush_encoder(pipeline);
        gst_element_set_state(pipeline, GST_STATE_NULL);
        gst_object_unref(pipeline);
    }
    if (src)
        gst_object_unref(src);

    pipeline = NULL;
    src = NULL;
}

static void finalize_recording_pipeline(CameraConfig *cfg, int timeout_ns)
{
    if (cfg->record_src)
    {
        gst_app_src_end_of_stream(GST_APP_SRC(cfg->record_src));
        gst_object_unref(cfg->record_src);
        cfg->record_src = NULL;
    }
    if (cfg->record_pipeline)
    {
        GstBus *bus = gst_element_get_bus(cfg->record_pipeline);
        if (bus)
        {
            GstMessage *msg = gst_bus_timed_pop_filtered(bus, 10 * GST_SECOND, GST_MESSAGE_EOS | GST_MESSAGE_ERROR);
            if (msg)
                gst_message_unref(msg);
            gst_object_unref(bus);
        }
        gst_element_set_state(cfg->record_pipeline, GST_STATE_NULL);
        gst_object_unref(cfg->record_pipeline);
        cfg->record_pipeline = NULL;
    }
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
/* Utility function: read camera configuration */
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

static void append_ai_log(int cam_index, const object_detect_result_list *od)
{
    time_t now = time(NULL);
    struct tm *t = localtime(&now);
    char ts[32];
    strftime(ts, sizeof(ts), "%Y-%m-%d %H:%M:%S", t);
    for (int i = 0; i < od->count; ++i)
    {
        const object_detect_result *r = &od->results[i];
        write_log(TAG_NOTIFICATION, "camera_thread %d: AI %s %.1f%% @ (%d,%d,%d,%d) %s",
                  cam_index, coco_cls_to_name(r->cls_id), r->prop * 100.f,
                  r->box.left, r->box.top, r->box.right, r->box.bottom, ts);
    }
}

static void draw_detections_on_frame(guint8 *data, int stride, const object_detect_result_list *od)
{
    cairo_surface_t *surface = cairo_image_surface_create_for_data(data, CAIRO_FORMAT_RGB24, WIDTH, HEIGHT, stride);
    cairo_t *cr = cairo_create(surface);
    cairo_set_source_rgba(cr, 1, 0, 0, 0.9); // red boxes
    cairo_set_line_width(cr, 2.0);
    for (int i = 0; i < od->count; ++i)
    {
        const object_detect_result *r = &od->results[i];
        int x = r->box.left;
        int y = r->box.top;
        int w = r->box.right - r->box.left;
        int h = r->box.bottom - r->box.top;
        cairo_rectangle(cr, x, y, w, h);
        cairo_stroke(cr);
        // Label with class, score, time
        time_t now = time(NULL);
        struct tm *t = localtime(&now);
        char ts[32];
        strftime(ts, sizeof(ts), "%H:%M:%S", t);
        char text[128];
        snprintf(text, sizeof(text), "%s %.1f%% %s", coco_cls_to_name(r->cls_id), r->prop * 100.f, ts);
        cairo_select_font_face(cr, "Sans", CAIRO_FONT_SLANT_NORMAL, CAIRO_FONT_WEIGHT_BOLD);
        cairo_set_font_size(cr, 16);
        cairo_set_source_rgba(cr, 1, 0, 0, 0.9);
        cairo_move_to(cr, x, y - 4);
        cairo_show_text(cr, text);
    }
    cairo_surface_flush(surface);
    cairo_destroy(cr);
    cairo_surface_destroy(surface);
}

static inline void bgrx_to_rgb(const guint8 *src, int src_stride, guint8 *dst, int width, int height)
{
    for (int y = 0; y < height; ++y)
    {
        const guint8 *s = src + y * src_stride;
        guint8 *d = dst + y * width * 3;
        for (int x = 0; x < width; ++x)
        {
            guint8 b = s[4 * x + 0];
            guint8 g = s[4 * x + 1];
            guint8 r = s[4 * x + 2];
            d[3 * x + 0] = r;
            d[3 * x + 1] = g;
            d[3 * x + 2] = b;
        }
    }
}

static void wait_for_camera_devices()
{
    const char *devices[MAX_CAMERAS] = {"/dev/video0", "/dev/video1", "/dev/video2", "/dev/video3"};
    int all_found = 0;
    while (!all_found)
    {
        all_found = 1;
        for (int i = 0; i < MAX_CAMERAS; i++)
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
            sleep(3);
        }
    }
}

/* format-location callback for splitmuxsink */
static gchar *format_location_callback(GstElement *splitmux, guint fragment_id, gpointer user_data)
{
    CameraConfig *cfg = (CameraConfig *)user_data;
    char filename[512];
    time_t now = time(NULL);
    generate_filename(filename, sizeof(filename), cfg->cam_index, now);
    append_video_to_daily_list(filename);
    long sd_storage = get_available_sd_space_kb(SD_MOUNT_POINT);
    write_log(TAG_NOTIFICATION, "camera_thread %d: New segment %s, SD free: %ld KB", cfg->cam_index, filename, sd_storage);
    return g_strdup(filename);
}

static void recording_controler(CameraConfig *cfg)
{
    int rt = check_SD();
    if (rt == -4)
    {
        if (cfg->recording_active == TRUE)
        {
            finalize_recording_pipeline(cfg, 100000);
            cfg->recording_active = FALSE;
        }
        delete_oldest_video_files_and_update_lists(SAVED_VIDEO_DIR, VIDEO_LIST_DIR);
    }
    else if (rt < 0 && cfg->recording_active == TRUE)
    {
        finalize_recording_pipeline(cfg, 100000);
        cfg->recording_active = FALSE;
    }
    else if (rt == 0)
    {
        if (!cfg->recording_active)
        {
            char filename[512];
            time_t now = time(NULL);
            generate_filename(filename, sizeof(filename), cfg->cam_index, now);
            cfg->record_pipeline = build_record_pipeline(filename);
            cfg->record_src = gst_bin_get_by_name(GST_BIN(cfg->record_pipeline), "recsrc");
            GstCaps *caps = gst_caps_new_simple("video/x-raw", "format", G_TYPE_STRING, "BGRx",
                                                "width", G_TYPE_INT, WIDTH, "height", G_TYPE_INT, HEIGHT,
                                                "framerate", GST_TYPE_FRACTION, 15, 1, NULL);
            gst_app_src_set_caps(GST_APP_SRC(cfg->record_src), caps);
            gst_caps_unref(caps);
            cfg->splitmuxsink = gst_bin_get_by_name(GST_BIN(cfg->record_pipeline), "splitmuxsink0");
            g_signal_connect(cfg->splitmuxsink, "format-location", G_CALLBACK(format_location_callback), cfg);
            gst_element_set_state(cfg->record_pipeline, GST_STATE_PLAYING);
            cfg->recording_start_time = now;
            cfg->recording_active = TRUE;
        }
        else if (cfg->recording_active && (time(NULL) - cfg->recording_start_time >= VIDEO_DURATION))
        {
            cfg->recording_start_time = time(NULL);
        }
    }
}

static void push_frame_to_src(GstElement *src, GstBuffer *buf, unsigned long long frame_num)
{
    if (!src || !buf)
        return;
    GstClockTime now = gst_clock_get_time(gst_element_get_clock(src));
    GstBuffer *copy = gst_buffer_copy(buf);
    GstClockTime base_time = gst_element_get_base_time(src);
    GST_BUFFER_PTS(copy) = now - base_time;
    GST_BUFFER_DTS(copy) = now;
    GST_BUFFER_DURATION(copy) = gst_util_uint64_scale_int(1, GST_SECOND, 15);
    GstFlowReturn ret;
    g_signal_emit_by_name(src, "push-buffer", copy, &ret);
    if (ret != GST_FLOW_OK)
    {
        write_log(TAG_ERROR, "push-buffer failed: %d", ret);
    }
    gst_buffer_unref(copy);
}

static void *camera_thread(void *arg)
{
    CameraConfig *cfg = (CameraConfig *)arg;
    write_log(TAG_NOTIFICATION, "camera_thread %d: ip:%s port:%d", cfg->cam_index, cfg->udp_ip, cfg->udp_port);

    // Init RKNN model per camera
    if (g_model_path == NULL || init_yolo11_model(g_model_path, &cfg->rknn_app_ctx) != 0)
    {
        write_log(TAG_ERROR, "camera_thread %d: init_yolo11_model failed", cfg->cam_index);
        return NULL;
    }

    cfg->capture_pipeline = build_capture_pipeline(cfg->device);
    cfg->appsink = gst_bin_get_by_name(GST_BIN(cfg->capture_pipeline), "sink");
    cfg->stream_pipeline = build_stream_pipeline(cfg->udp_ip, cfg->udp_port);
    cfg->stream_src = gst_bin_get_by_name(GST_BIN(cfg->stream_pipeline), "stream_src");
    GstCaps *caps = gst_caps_new_simple("video/x-raw", "format", G_TYPE_STRING, "BGRx", "width", G_TYPE_INT, WIDTH,
                                        "height", G_TYPE_INT, HEIGHT, "framerate", GST_TYPE_FRACTION, 15, 1, NULL);
    gst_app_src_set_caps(GST_APP_SRC(cfg->stream_src), caps);
    gst_caps_unref(caps);
    cfg->udpsink = gst_bin_get_by_name(GST_BIN(cfg->stream_pipeline), "udpsink0");

    if (!cfg->capture_pipeline || !cfg->appsink || !cfg->stream_pipeline || !cfg->stream_src || !cfg->udpsink)
    {
        write_log(TAG_ERROR, "camera_thread %d: pipeline init failed", cfg->cam_index);
        release_yolo11_model(&cfg->rknn_app_ctx);
        return NULL;
    }
    cfg->streaming_active = TRUE;

    cfg->record_pipeline = NULL;
    cfg->record_src = NULL;
    cfg->recording_active = FALSE;
    cfg->recording_start_time = 0;

    gst_element_set_state(cfg->capture_pipeline, GST_STATE_PLAYING);
    gst_element_set_state(cfg->stream_pipeline, GST_STATE_PLAYING);

    GstSample *sample;
    GstBuffer *buffer;
    GstBuffer *writable;
    cfg->frame_count = 0;

    // Process every frame
    while (!exit_flag)
    {
        if (check_available_ram(REQUIRED_RAM_KB) == 0)
        {
            write_log(TAG_ERROR, "camera_thread %d: RAM LOW", cfg->cam_index);
            exit_flag = 1;
            break;
        }
        recording_controler(cfg);

        CameraConfig update_cfg;
        memset(&update_cfg, 0, sizeof(update_cfg));
        playback_and_stream_controller(cfg, &update_cfg);
        /* Giai phong bo nho update_cfg sau khi su dung xong */
        if (update_cfg.udp_ip)
            free(update_cfg.udp_ip);

        sample = gst_app_sink_pull_sample(GST_APP_SINK(cfg->appsink));
        if (!sample)
        {
            usleep(60000);
            break;
        }
        buffer = gst_sample_get_buffer(sample);
        if (!buffer)
        {
            gst_sample_unref(sample);
            continue;
        }
        writable = gst_buffer_make_writable(gst_buffer_ref(buffer));
        if (!writable)
        {
            gst_sample_unref(sample);
            continue;
        }

        GstMapInfo map;
        if (gst_buffer_map(writable, &map, GST_MAP_WRITE))
        {
            // Run AI at 15 fps (each frame)
            image_buffer_t src_rgb;
            memset(&src_rgb, 0, sizeof(src_rgb));
            src_rgb.width = WIDTH;
            src_rgb.height = HEIGHT;
            src_rgb.format = IMAGE_FORMAT_RGB888;
            src_rgb.size = WIDTH * HEIGHT * 3;
            src_rgb.virt_addr = (unsigned char *)malloc(src_rgb.size);
            if (src_rgb.virt_addr)
            {
                bgrx_to_rgb(map.data, WIDTH * 4, src_rgb.virt_addr, WIDTH, HEIGHT);
                object_detect_result_list od_results;
                memset(&od_results, 0, sizeof(od_results));
                int rt = inference_yolo11_model(&cfg->rknn_app_ctx, &src_rgb, &od_results);
                if (rt == 0)
                {
                    append_ai_log(cfg->cam_index, &od_results);
                    draw_detections_on_frame(map.data, WIDTH * 4, &od_results);
                }
                free(src_rgb.virt_addr);
            }

            draw_overlay(map.data, WIDTH * 4, &cfg->display_info);

            cfg->frame_count++;
            if (cfg->recording_active)
            {
                push_frame_to_src(cfg->record_src, writable, cfg->frame_count);
            }
            if (cfg->streaming_active)
            {
                push_frame_to_src(cfg->stream_src, writable, cfg->frame_count);
            }
            gst_buffer_unmap(writable, &map);
        }
        gst_buffer_unref(writable);
        gst_sample_unref(sample);
    }

    // Cleanup
    write_log(TAG_NOTIFICATION, "camera_thread %d: Cleaning up...", cfg->cam_index);
    finalize_pipeline(cfg->stream_pipeline, cfg->stream_src, cfg);
    cfg->stream_pipeline = NULL;
    cfg->stream_src = NULL;
    finalize_recording_pipeline(cfg, 100000);
    if (cfg->capture_pipeline)
    {
        gst_element_set_state(cfg->capture_pipeline, GST_STATE_NULL);
        if (cfg->appsink)
            gst_object_unref(cfg->appsink);
        gst_object_unref(cfg->capture_pipeline);
    }
    release_yolo11_model(&cfg->rknn_app_ctx);
    return NULL;
}

int main(int argc, char *argv[])
{
    if (PRINT_ENABLE == 0)
    {
        freopen("/root/camera_service_stdout.log", "w", stdout);
        freopen("/root/camera_service_stderr.log", "w", stderr);
    }

    if (argc < 2)
    {
        fprintf(stderr, "Usage: %s <yolo11_model.rknn>\n", argv[0]);
        return 1;
    }
    g_model_path = argv[1];

    if (sysinfo(&sys_info) == 0)
        g_time_camtask_start = sys_info.uptime;

    wait_for_camera_devices();
    lock_fd = open("/tmp/cameratasks.lock", O_CREAT | O_EXCL, 0644);
    if (lock_fd == -1)
    {
        write_log(TAG_ERROR, "main: Another instance already running");
        return 1;
    }

    set_oom_score_adj(500);
    increase_fd_limit(65536);
    int rt = write_status_file(STS_RUNNING);
    if (rt != 0)
        write_log(TAG_ERROR, "main: status file error %d", rt);

    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);
    signal(SIGQUIT, signal_handler);
    signal(SIGHUP, signal_handler);
    signal(SIGCHLD, sigchld_handler);

    setenv("GST_VIDEOCONVERT_MAX_THREADS", "1", 1);
    gst_init(&argc, &argv);

    // Initialize YOLO11 post process (labels, etc.)
    init_post_process();

    long sd_storage = get_available_sd_space_kb(SD_MOUNT_POINT);
    write_log(TAG_NOTIFICATION, "main: SD free: %ld KB", sd_storage);

    if (check_rss_kb(RSS_THRESHOLD_KB) == 1)
    {
        write_log(TAG_ERROR, "main: RSS too high");
        exit_flag = 1;
    }
    else if (check_available_ram(REQUIRED_RAM_KB) == 0)
    {
        write_log(TAG_ERROR, "main: Insufficient RAM");
        exit_flag = 1;
    }
    else
    {
        pthread_t threads[MAX_CAMERAS];
        int started[MAX_CAMERAS] = {0};
        for (int i = 0; i < MAX_CAMERAS; ++i)
        {
            int rc = pthread_create(&threads[i], NULL, camera_thread, &g_camcfg[i]);
            if (rc != 0)
            {
                write_log(TAG_ERROR, "Create thread failed %d", i);
                break;
            }
            started[i] = 1;
            sleep(1);
        }
        for (int i = 0; i < MAX_CAMERAS; ++i)
            if (started[i])
                pthread_join(threads[i], NULL);
    }

    deinit_post_process();
    gst_deinit();
    cleanup_lock_file();
    write_status_file(STS_STOPPED);
    return exit_flag ? 0 : -1;
}
