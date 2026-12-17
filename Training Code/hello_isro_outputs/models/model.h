#ifndef KWS_HGB_MODEL_H
#define KWS_HGB_MODEL_H
#include <stdint.h>

#define KWS_HGB_FEATURE_COUNT 52
#define KWS_HGB_CLASS_COUNT 3

extern const char * const kws_hgb_class_names[KWS_HGB_CLASS_COUNT];

int kws_hgb_predict_class_float(const float *input, float *probabilities);
void kws_hgb_quantize_features(const float *input, int8_t *output);
int kws_hgb_predict_class_int8(const int8_t *input, float *probabilities);

#endif
