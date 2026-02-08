from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array

# Parameters
img_width, img_height = 160, 160
batch_size = 32
initial_epochs = 12
fine_tune_epochs = 16
learning_rate = 1e-4
fine_tune_lr = 3e-5

# Augmented data w/ validation split
train_datagen = ImageDataGenerator(
    rescale=1. / 255,
    validation_split=0.2,
    rotation_range=30,
    width_shift_range=0.2,
    height_shift_range=0.2,
    shear_range=0.2,
    zoom_range=0.2,
    horizontal_flip=True,
    fill_mode='nearest'
)

trainData = train_datagen.flow_from_directory(
    'train/',
    target_size=(img_width, img_height),
    batch_size=batch_size,
    class_mode='binary',
    subset='training'
)

valData = train_datagen.flow_from_directory(
    'train/',
    target_size=(img_width, img_height),
    batch_size=batch_size,
    class_mode='binary',
    subset='validation'
)

# Load base model
base_model = MobileNetV2(input_shape=(img_width, img_height, 3), include_top=False, weights='imagenet')
base_model.trainable = False

x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=output)

# Compile and train head
model.compile(optimizer=Adam(learning_rate=learning_rate), loss='binary_crossentropy', metrics=['accuracy'])

print("Training top layers only...")
model.fit(
    trainData,
    validation_data=valData,
    epochs=initial_epochs
)

# Unfreeze top layers for fine-tuning
fine_tune_at = 75
for layer in base_model.layers[fine_tune_at:]:
    layer.trainable = True

# Compile again for fine-tuning
model.compile(optimizer=Adam(learning_rate=fine_tune_lr), loss='binary_crossentropy', metrics=['accuracy'])

print("Fine-tuning the last MobileNetV2 layers...")
model.fit(
    trainData,
    validation_data=valData,
    epochs=fine_tune_epochs
)

# Save model
model.save_weights('modelv2.weights.h5')
model.save('modelv2.keras')
