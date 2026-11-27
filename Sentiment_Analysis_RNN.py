#!/usr/bin/env python
# coding: utf-8

# In[1]:


import pandas as pd

df = pd.read_csv("IMDB Dataset.csv")

df.head()


# In[2]:


print("Dataset shape:", df.shape)
df.info()


# In[3]:


df["sentiment"].value_counts()


# In[4]:


import matplotlib.pyplot as plt

df["sentiment"].value_counts().plot(
    kind="bar",
    color=["green", "red"]
)

plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.xticks(rotation=0)
plt.show()


# In[5]:


df["label"] = df["sentiment"].map({
    "positive": 1,
    "negative": 0
})

df.head()


# In[6]:


import re

def clean_text(text):
    text = text.lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[^a-z\s']", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_review"] = df["review"].apply(clean_text)

df[["review", "clean_review"]].head()


# In[7]:


from sklearn.model_selection import train_test_split

X = df["clean_review"]
y = df["label"]

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.2,
    random_state=42, stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5,
    random_state=42, stratify=y_temp
)

print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))


# In[8]:


import tensorflow as tf

print("TensorFlow version:", tf.__version__)


# In[9]:


from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

vocab_size = 10000
max_length = 200

tokenizer = Tokenizer(
    num_words=vocab_size,
    oov_token="<OOV>"
)

tokenizer.fit_on_texts(X_train)

train_sequences = tokenizer.texts_to_sequences(X_train)
val_sequences = tokenizer.texts_to_sequences(X_val)
test_sequences = tokenizer.texts_to_sequences(X_test)

print(train_sequences[0][:20])


# In[10]:


X_train_pad = pad_sequences(
    train_sequences, maxlen=max_length,
    padding="post", truncating="post"
)

X_val_pad = pad_sequences(
    val_sequences, maxlen=max_length,
    padding="post", truncating="post"
)

X_test_pad = pad_sequences(
    test_sequences, maxlen=max_length,
    padding="post", truncating="post"
)

print("Training:", X_train_pad.shape)
print("Validation:", X_val_pad.shape)
print("Testing:", X_test_pad.shape)


# In[11]:


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Embedding
from tensorflow.keras.layers import SimpleRNN, Dense, Dropout

tf.keras.utils.set_random_seed(42)

model = Sequential([
    Input(shape=(max_length,)),
    Embedding(vocab_size, 64, mask_zero=True),
    SimpleRNN(64),
    Dropout(0.3),
    Dense(1, activation="sigmoid")
])

model.summary()


# In[12]:


model.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

print("Model compiled successfully!")


# In[13]:


from tensorflow.keras.callbacks import EarlyStopping

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=2,
    restore_best_weights=True
)

history = model.fit(
    X_train_pad,
    y_train.to_numpy(),
    validation_data=(X_val_pad, y_val.to_numpy()),
    epochs=8,
    batch_size=128,
    callbacks=[early_stop]
)


# In[14]:


loss, accuracy = model.evaluate(
    X_test_pad,
    y_test.to_numpy()
)

print(f"Test Accuracy: {accuracy * 100:.2f}%")
print(f"Test Loss: {loss:.4f}")


# In[15]:


baseline_model = model
baseline_history = history
baseline_accuracy = accuracy

baseline_model.save("baseline_rnn.keras")


# In[16]:


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Input, Embedding
from tensorflow.keras.layers import SimpleRNN, Dense, Dropout
from tensorflow.keras.optimizers import Adam

tf.keras.utils.set_random_seed(42)

model_v2 = Sequential([
    Input(shape=(max_length,)),
    Embedding(vocab_size, 64, mask_zero=True),
    SimpleRNN(64),
    Dropout(0.5),
    Dense(1, activation="sigmoid")
])

model_v2.compile(
    optimizer=Adam(
        learning_rate=0.0003,
        clipnorm=1.0
    ),
    loss="binary_crossentropy",
    metrics=["accuracy"]
)

model_v2.summary()


# In[17]:


from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.callbacks import ReduceLROnPlateau

early_stop = EarlyStopping(
    monitor="val_loss",
    patience=5,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor="val_loss",
    factor=0.5,
    patience=2,
    min_lr=0.000001,
    verbose=1
)

history_v2 = model_v2.fit(
    X_train_pad,
    y_train.to_numpy(),
    validation_data=(X_val_pad, y_val.to_numpy()),
    epochs=100,
    batch_size=128,
    callbacks=[early_stop, reduce_lr]
)


# In[18]:


loss_v2, accuracy_v2 = model_v2.evaluate(
    X_test_pad,
    y_test.to_numpy()
)

print(f"Test Accuracy: {accuracy_v2 * 100:.2f}%")
print(f"Test Loss: {loss_v2:.4f}")

print(f"Accuracy Improvement: "
      f"{(accuracy_v2 - baseline_accuracy)*100:.2f}%")


# In[19]:


from sklearn.metrics import classification_report

y_prob_v2 = model_v2.predict(X_test_pad).ravel()

y_pred_v2 = (y_prob_v2 >= 0.5).astype(int)

print(classification_report(
    y_test,
    y_pred_v2,
    target_names=["Negative", "Positive"],
    digits=4
))


# In[20]:


from sklearn.metrics import ConfusionMatrixDisplay

plt.figure(figsize=(7, 6))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred_v2,
    display_labels=["Negative", "Positive"],
    cmap="Blues",
    values_format="d"
)

plt.title("Improved RNN - Confusion Matrix")
plt.show()


# In[21]:


plt.figure(figsize=(8, 5))

models = ["Baseline RNN", "Improved RNN"]

accuracies = [
    baseline_accuracy * 100,
    accuracy_v2 * 100
]

bars = plt.bar(
    models,
    accuracies,
    color=["steelblue", "seagreen"],
    width=0.5
)

plt.bar_label(bars, fmt="%.2f%%", padding=4)

plt.ylim(0, 100)
plt.ylabel("Test Accuracy (%)")
plt.title("RNN Models Performance Comparison")
plt.grid(axis="y", alpha=0.3)
plt.show()


# In[22]:


fig, axes = plt.subplots(1, 2, figsize=(14, 5))

epochs_range = range(
    1, len(history_v2.history["accuracy"]) + 1
)

axes[0].plot(
    epochs_range,
    history_v2.history["accuracy"],
    marker="o", label="Training"
)

axes[0].plot(
    epochs_range,
    history_v2.history["val_accuracy"],
    marker="o", label="Validation"
)

axes[0].axvline(4, color="green", linestyle="--",
                label="Best Epoch")

axes[0].set_title("Model Accuracy")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(
    epochs_range,
    history_v2.history["loss"],
    marker="o", label="Training"
)

axes[1].plot(
    epochs_range,
    history_v2.history["val_loss"],
    marker="o", label="Validation"
)

axes[1].axvline(4, color="green", linestyle="--",
                label="Best Epoch")

axes[1].set_title("Model Loss")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Loss")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.show()


# In[24]:


def predict_sentiment(text):

    cleaned = clean_text(text)

    sequence = tokenizer.texts_to_sequences([cleaned])

    padded = pad_sequences(
        sequence,
        maxlen=max_length,
        padding="post",
        truncating="post"
    )

    probability = float(
        model_v2.predict(padded, verbose=0)[0][0]
    )

    if probability >= 0.5:
        return "Positive", probability * 100

    return "Negative", (1 - probability) * 100


# In[25]:


reviews = [
    "This movie was absolutely amazing!",
    "I hated this movie. It was boring.",
    "The actors were excellent.",
    "This is the worst film I have ever seen.",
    "I really enjoyed watching this movie.",
    "The story was disappointing.",
    "I did not like this movie."
]

for review in reviews:

    sentiment, score = predict_sentiment(review)

    print("Review:", review)
    print("Sentiment:", sentiment)
    print(f"Score: {score:.2f}%")
    print("-" * 60)


# In[26]:


import pickle

model_v2.save("sentiment_rnn_final.keras")

with open("tokenizer.pkl", "wb") as file:
    pickle.dump(tokenizer, file)

print("Final model saved successfully!")


# In[27]:


import tkinter as tk
from tkinter import messagebox

def analyze():

    review = text_input.get("1.0", tk.END).strip()

    if not review:
        messagebox.showwarning(
            "Warning",
            "Please enter a movie review."
        )
        return

    sentiment, score = predict_sentiment(review)

    color = "#15803d" if sentiment == "Positive" else "#dc2626"

    result_label.config(
        text=sentiment.upper(),
        fg=color
    )

    score_label.config(
        text=f"Prediction Score: {score:.2f}%"
    )


def clear():

    text_input.delete("1.0", tk.END)

    result_label.config(
        text="Waiting for analysis...",
        fg="#64748b"
    )

    score_label.config(text="")


root = tk.Tk()
root.title("Sentiment Analysis using RNN")
root.geometry("750x600")
root.configure(bg="#f0f4f8")

# Header
header = tk.Frame(root, bg="#17365d")
header.pack(fill="x")

tk.Label(
    header,
    text="SENTIMENT ANALYSIS",
    font=("Arial", 24, "bold"),
    bg="#17365d",
    fg="white"
).pack(pady=(20, 5))

tk.Label(
    header,
    text="Deep Learning - Recurrent Neural Network",
    font=("Arial", 12),
    bg="#17365d",
    fg="white"
).pack(pady=(0, 20))

# Model information
tk.Label(
    root,
    text=f"Model Test Accuracy: {accuracy_v2*100:.2f}%",
    font=("Arial", 16, "bold"),
    bg="#f0f4f8",
    fg="#15803d"
).pack(pady=15)

tk.Label(
    root,
    text="Enter your movie review:",
    font=("Arial", 12, "bold"),
    bg="#f0f4f8"
).pack()

# Text input
text_input = tk.Text(
    root,
    height=6,
    width=65,
    font=("Arial", 12),
    wrap="word",
    relief="solid",
    bd=1
)

text_input.pack(padx=25, pady=10)

# Buttons
button_frame = tk.Frame(root, bg="#f0f4f8")
button_frame.pack(pady=10)

tk.Button(
    button_frame,
    text="Analyze Sentiment",
    command=analyze,
    bg="#17365d",
    fg="white",
    font=("Arial", 12, "bold"),
    width=22,
    cursor="hand2"
).pack(side="left", padx=8)

tk.Button(
    button_frame,
    text="Clear",
    command=clear,
    font=("Arial", 12),
    width=10,
    cursor="hand2"
).pack(side="left", padx=8)

# Prediction result
result_label = tk.Label(
    root,
    text="Waiting for analysis...",
    font=("Arial", 23, "bold"),
    bg="#f0f4f8",
    fg="#64748b"
)

result_label.pack(pady=(20, 5))

score_label = tk.Label(
    root,
    text="",
    font=("Arial", 14),
    bg="#f0f4f8"
)

score_label.pack()

# Footer
tk.Label(
    root,
    text="Developed by BOUAKKAZ Abdelkarim",
    font=("Arial", 10),
    bg="#f0f4f8",
    fg="#64748b"
).pack(side="bottom", pady=15)

root.mainloop()


# In[ ]:




