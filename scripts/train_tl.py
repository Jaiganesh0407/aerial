from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras import layers, models

def build_tl_model(input_shape=(224,224,3), num_classes=1):
    base = EfficientNetB0(include_top=False, input_shape=input_shape, weights='imagenet')
    base.trainable = False
    x = layers.GlobalAveragePooling2D()(base.output)
    x = layers.Dropout(0.3)(x)
    if num_classes==1:
        out = layers.Dense(1, activation='sigmoid')(x)
    else:
        out = layers.Dense(num_classes, activation='softmax')(x)
    model = models.Model(inputs=base.input, outputs=out)
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    return model
