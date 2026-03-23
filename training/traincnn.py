
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.regularizers import l2
from tensorflow.keras.utils import Sequence
from sklearn.metrics import confusion_matrix, accuracy_score
from google.colab import drive


drive.mount('/content/drive')


SAVE_DIR = '/content/drive/MyDrive/lasttiming'
X_path = f"{SAVE_DIR}/final_X.npy"  
y_path = f"{SAVE_DIR}/final_y.npy"   

y = np.load(y_path)


indices_0 = np.where(y==0)[0]  
indices_1 = np.where(y==1)[0]  


n0 = len(indices_0)
n1 = len(indices_1)
repeat_factor = int(np.ceil(n0 / n1))
indices_1_oversampled = np.tile(indices_1, repeat_factor)[:n0]
\
all_indices = np.concatenate([indices_0, indices_1_oversampled])
np.random.seed(42)
np.random.shuffle(all_indices)

split_idx = int(0.8 * len(all_indices))
train_indices = all_indices[:split_idx]
val_indices   = all_indices[split_idx:]


class NPYGenerator(Sequence):
    def __init__(self, X_path, y, indices, batch_size=16, augment=False):
        self.X = np.load(X_path, mmap_mode='r')
        self.y = y
        self.indices = indices
        self.batch_size = batch_size
        self.augment = augment

    def __len__(self):
        return int(np.ceil(len(self.indices)/self.batch_size))

    def __getitem__(self, idx):
        batch_idx = self.indices[idx*self.batch_size:(idx+1)*self.batch_size]
        batch_X = self.X[batch_idx].astype(np.float16) / 255.0
        batch_y = self.y[batch_idx].astype(np.float32)

        if self.augment:
           
            batch_X = np.array([np.fliplr(x) if np.random.rand()<0.5 else x for x in batch_X])

        return batch_X, batch_y

    def on_epoch_end(self):
        np.random.shuffle(self.indices)


train_gen = NPYGenerator(X_path, y, train_indices, batch_size=16, augment=True)
val_gen   = NPYGenerator(X_path, y, val_indices, batch_size=16, augment=False)


input_shape = (64,64,3)
model = Sequential([
    Conv2D(32, (3,3), activation='relu', padding='same', input_shape=input_shape, kernel_regularizer=l2(1e-4)),
    BatchNormalization(),
    Conv2D(32, (3,3), activation='relu', padding='same', kernel_regularizer=l2(1e-4)),
    MaxPooling2D((2,2)),
    Dropout(0.4),

    Conv2D(64, (3,3), activation='relu', padding='same', kernel_regularizer=l2(1e-4)),
    BatchNormalization(),
    Conv2D(64, (3,3), activation='relu', padding='same', kernel_regularizer=l2(1e-4)),
    MaxPooling2D((2,2)),
    Dropout(0.4),

    Conv2D(128, (3,3), activation='relu', padding='same', kernel_regularizer=l2(1e-4)),
    MaxPooling2D((2,2)),
    Dropout(0.5),

    Flatten(),
    Dense(256, activation='relu', kernel_regularizer=l2(1e-4)),
    Dropout(0.5),
    Dense(1, activation='sigmoid')
])

model.compile(optimizer=Adam(1e-4), loss='binary_crossentropy', metrics=['accuracy'])
model.summary()

history = model.fit(
    train_gen,
    validation_data=val_gen,
    epochs=20
)

model.save(f"{SAVE_DIR}/document_forgery_cnn_final.h5")
print("✅ Model saved successfully!")


val_X = np.load(X_path, mmap_mode='r')[val_indices].astype(np.float16) / 255.0
val_y = y[val_indices]


y_pred_prob = model.predict(val_X, batch_size=32)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()


acc = accuracy_score(val_y, y_pred)
print(f"\n✅ Validation Accuracy: {acc*100:.2f}%")


cm = confusion_matrix(val_y, y_pred)
print("\nConfusion Matrix:")
print(cm)
