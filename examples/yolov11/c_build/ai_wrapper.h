#ifndef AI_WRAPPER_H
#define AI_WRAPPER_H

#ifdef __cplusplus
extern "C"
{
#endif

// Simple C-friendly detection result types
#define AI_MAX_DETECTIONS 10

    typedef struct
    {
        int left;
        int top;
        int right;
        int bottom;
        int cls_id;
        float score;
    } ai_det_t;

    typedef struct
    {
        int count;
        ai_det_t det[AI_MAX_DETECTIONS];
    } ai_result_list_t;

    // Opaque handle to YOLO11 model context
    typedef void *ai_handle_t;

    // Global init/deinit (labels, postprocess, etc.)
    int yolo11_c_global_init(void);
    void yolo11_c_global_deinit(void);

    // Per-model (per-camera) init/deinit
    int yolo11_c_init(const char *model_path, ai_handle_t *out_handle);
    void yolo11_c_deinit(ai_handle_t handle);

    // Inference on RGB input (width x height x 3)
    int yolo11_c_infer(ai_handle_t handle,
                       const unsigned char *rgb,
                       int width,
                       int height,
                       ai_result_list_t *out);

    // Get COCO label by class id
    const char *yolo11_c_label(int cls_id);

#ifdef __cplusplus
}
#endif

#endif // AI_WRAPPER_H
