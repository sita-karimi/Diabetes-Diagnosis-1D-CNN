import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_diabetes
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc

class_names = ['Healthy', 'Diabetic']


diabetes = load_diabetes()
X = diabetes.data
y = diabetes.target


y = (y > 127).astype(int)


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


X_train_mean = X_train.mean(axis=0)
X_train_std = X_train.std(axis=0)
X_train_std[X_train_std == 0] = 1e-8

X_train = (X_train - X_train_mean) / X_train_std
X_test = (X_test - X_train_mean) / X_train_std


X_train = X_train.reshape(-1, 10, 1)
X_test = X_test.reshape(-1, 10, 1)


model = keras.Sequential([
    layers.Conv1D(32, 3, activation='relu', input_shape=(10, 1)),
    layers.BatchNormalization(),
    layers.MaxPooling1D(2),

    layers.Conv1D(64, 3, activation='relu'),
    layers.BatchNormalization(),
    layers.MaxPooling1D(2),

    layers.GlobalAveragePooling1D(),

    layers.Dense(128, activation='relu'),
    layers.Dropout(0.5),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(1, activation='sigmoid')
])


model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy', keras.metrics.AUC(name='auc'),
             keras.metrics.Recall(name='recall'),
             keras.metrics.Precision(name='precision')],
    weighted_metrics=[]
)

#author=sita karimi
history = model.fit(
    X_train, y_train,
    validation_split=0.2,
    epochs=30,
    batch_size=32,
    verbose=1
)


y_pred_prob = model.predict(X_test)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()

cm = confusion_matrix(y_test, y_pred)

print("\n" + "=" * 60)
print("Classification Report")
print("=" * 60)
print(classification_report(y_test, y_pred, target_names=class_names))


cm_percentage = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100
labels = np.empty_like(cm, dtype=object)
for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        labels[i, j] = f'{cm[i, j]}\n({cm_percentage[i, j]:.1f}%)'

plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=labels, fmt='', cmap='Blues',
            xticklabels=class_names,
            yticklabels=class_names,
            cbar_kws={'label': 'Count'},
            annot_kws={'size': 12, 'weight': 'bold', 'va': 'center', 'ha': 'center'})
plt.title('Confusion Matrix - Diabetes Diagnosis\n(Count with Percentage)', fontsize=16, pad=20)
plt.ylabel('True Label', fontsize=14)
plt.xlabel('Predicted Label', fontsize=14)
plt.tight_layout()
plt.show()

#author=sita karimi
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=class_names,
            yticklabels=class_names)
axes[0].set_title('Confusion Matrix (Counts)', fontsize=14)
axes[0].set_ylabel('True Label', fontsize=12)
axes[0].set_xlabel('Predicted Label', fontsize=12)

sns.heatmap(cm_percentage, annot=True, fmt='.1f', cmap='Reds', ax=axes[1],
            xticklabels=class_names,
            yticklabels=class_names)
axes[1].set_title('Confusion Matrix (Percentage %)', fontsize=14)
axes[1].set_ylabel('True Label', fontsize=12)
axes[1].set_xlabel('Predicted Label', fontsize=12)

plt.suptitle('Diabetes Diagnosis Performance', fontsize=16, y=1.02)
plt.tight_layout()
plt.show()


fpr, tpr, thresholds = roc_curve(y_test, y_pred_prob)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve)')
plt.legend(loc="lower right")
plt.grid(True, alpha=0.3)
plt.show()


plt.figure(figsize=(10, 6))
plt.hist(y_pred_prob[y_test == 0], bins=30, alpha=0.5, label=f'{class_names[0]} (Actual)', color='blue')
plt.hist(y_pred_prob[y_test == 1], bins=30, alpha=0.5, label=f'{class_names[1]} (Actual)', color='red')
plt.axvline(x=0.5, color='black', linestyle='--', label='Threshold (0.5)')
plt.xlabel('Predicted Probability')
plt.ylabel('Frequency')
plt.title('Distribution of Predicted Probabilities')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()