from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.preprocessing.image import ImageDataGenerator, img_to_array

# Parameters
img_width, img_height = 160, 160
batch_size = 32
initial_epochs = 12
fine_tune_epochs = 12
learning_rate = 1e-4
fine_tune_lr = 1e-5

# Data generator
trainRescale = ImageDataGenerator(rescale=1. / 255)

trainData = trainRescale.flow_from_directory(
    'train/',
    target_size=(img_width, img_height),
    batch_size=batch_size,
    class_mode='binary'
)

# Load base model
base_model = MobileNetV2(input_shape=(img_width, img_height, 3),
                         include_top=False,
                         weights='imagenet')
base_model.trainable = False

# Add custom head
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu')(x)
x = Dropout(0.5)(x)
output = Dense(1, activation='sigmoid')(x)

model = Model(inputs=base_model.input, outputs=output)

# Compile and train head
model.compile(
    optimizer=Adam(learning_rate=learning_rate),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("Training top layers only...")
model.fit(trainData, epochs=initial_epochs)

# Unfreeze the top layers of MobileNetV2
fine_tune_at = 100
for layer in base_model.layers[fine_tune_at:]:
    layer.trainable = True

# Recompile with lower learning rate
model.compile(
    optimizer=Adam(learning_rate=fine_tune_lr),
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("Fine-tuning the last MobileNetV2 layers...")
model.fit(trainData, epochs=fine_tune_epochs)

# Save model
model.save_weights('modelv1.weights.h5')
model.save('modelv1.keras')
