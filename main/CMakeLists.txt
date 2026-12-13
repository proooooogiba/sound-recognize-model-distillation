idf_component_register(
    SRCS "main.cpp" "features.cpp"
    INCLUDE_DIRS "."
    PRIV_REQUIRES esp_adc
    EMBED_FILES "model.tflite"
)
