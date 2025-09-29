// C++ wrapper that bridges YOLO11 C++ API to C
#include <cstring>
#include <cstdlib>
#include <stdio.h>
#include <math.h>
extern "C"
{
#include "ai_wrapper.h"
}

#include "../cpp/yolo11.h"

int yolo11_c_global_init(void)
{
    init_post_process();
    return 0;
}

void yolo11_c_global_deinit(void)
{
    deinit_post_process();
}

int yolo11_c_init(const char *model_path, ai_handle_t *out_handle)
{
    if (!model_path || !out_handle)
        return -1;
    rknn_app_context_t *ctx = new (std::nothrow) rknn_app_context_t();
    if (!ctx)
        return -2;
    memset(ctx, 0, sizeof(*ctx));
    if (init_yolo11_model(model_path, ctx) != 0)
    {
        delete ctx;
        return -3;
    }
    *out_handle = (ai_handle_t)ctx;
    return 0;
}

void yolo11_c_deinit(ai_handle_t handle)
{
    if (!handle)
        return;
    rknn_app_context_t *ctx = reinterpret_cast<rknn_app_context_t *>(handle);
    release_yolo11_model(ctx);
    delete ctx;
}

int yolo11_c_infer(ai_handle_t handle,
                   const unsigned char *rgb,
                   int width,
                   int height,
                   ai_result_list_t *out)
{
    if (!handle || !rgb || !out || width <= 0 || height <= 0)
    {
        printf("yolo11_c_infer: Invalid input parameters\n");
        return -1;
    }

    rknn_app_context_t *ctx = reinterpret_cast<rknn_app_context_t *>(handle);
    if (!ctx)
    {
        printf("yolo11_c_infer: Invalid handle\n");
        return -1;
    }

    const int model_width = 640;
    const int model_height = 640;

    // Tính letterbox: Giữ aspect ratio, pad đen
    float scale_w = (float)model_width / width;
    float scale_h = (float)model_height / height;
    float scale = fminf(scale_w, scale_h); // Giữ aspect ratio bằng scale nhỏ nhất
    int new_width = (int)(width * scale);
    int new_height = (int)(height * scale);
    int x_pad = (model_width - new_width) / 2;   // Pad trái/phải
    int y_pad = (model_height - new_height) / 2; // Pad trên/dưới

    // Allocate memory for padded image
    unsigned char *padded_rgb = new (std::nothrow) unsigned char[model_width * model_height * 3];
    if (!padded_rgb)
    {
        printf("yolo11_c_infer: Memory allocation failed for padded buffer\n");
        return -2;
    }
    memset(padded_rgb, 0, model_width * model_height * 3); // Điền đen cho pad

    // Copy input resized vào center (letterbox)
    float x_ratio = (float)(width - 1) / (new_width - 1);
    float y_ratio = (float)(height - 1) / (new_height - 1);
    for (int i = 0; i < new_height; i++)
    {
        for (int j = 0; j < new_width; j++)
        {
            int px = (int)(j * x_ratio);
            int py = (int)(i * y_ratio);
            px = px < 0 ? 0 : (px >= width ? width - 1 : px);
            py = py < 0 ? 0 : (py >= height ? height - 1 : py);
            int src_idx = (py * width + px) * 3;
            int dst_idx = ((i + y_pad) * model_width + (j + x_pad)) * 3;
            padded_rgb[dst_idx] = rgb[src_idx];         // R
            padded_rgb[dst_idx + 1] = rgb[src_idx + 1]; // G
            padded_rgb[dst_idx + 2] = rgb[src_idx + 2]; // B
        }
    }

    // Prepare image buffer for inference
    image_buffer_t src;
    memset(&src, 0, sizeof(src));
    src.width = model_width;
    src.height = model_height;
    src.format = IMAGE_FORMAT_RGB888;
    src.size = model_width * model_height * 3;
    src.virt_addr = padded_rgb;

    object_detect_result_list dets;
    memset(&dets, 0, sizeof(dets));

    // Perform inference with resized input
    printf("yolo11_c_infer: Starting inference\n");
    int rt = inference_yolo11_model(ctx, &src, &dets);
    if (rt != 0)
    {
        printf("yolo11_c_infer: Inference failed with code %d\n", rt);
        delete[] padded_rgb;
        return -2;
    }
    printf("yolo11_c_infer: Inference completed, detected %d objects\n", dets.count);

    // Copy results to output
    out->count = dets.count;
    if (out->count > AI_MAX_DETECTIONS)
    {
        out->count = AI_MAX_DETECTIONS;
    }
    for (int i = 0; i < out->count; ++i)
    {
        // Scale bbox back: Adjust for pad and scale
        float x1 = (dets.results[i].box.left - x_pad) / scale;
        float y1 = (dets.results[i].box.top - y_pad) / scale;
        float x2 = (dets.results[i].box.right - x_pad) / scale;
        float y2 = (dets.results[i].box.bottom - y_pad) / scale;
        out->det[i].left = (int)x1;
        out->det[i].top = (int)y1;
        out->det[i].right = (int)x2;
        out->det[i].bottom = (int)y2;
        out->det[i].cls_id = dets.results[i].cls_id;
        out->det[i].score = dets.results[i].prop;
    }

    // Clean up
    delete[] padded_rgb;
    printf("yolo11_c_infer: Cleanup completed, returning %d\n", out->count);

    return 0;
}

const char *yolo11_c_label(int cls_id)
{
    return coco_cls_to_name(cls_id);
}
