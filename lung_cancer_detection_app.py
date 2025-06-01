
import tkinter as tk
from tkinter import filedialog, Label, Button, Frame
from PIL import Image, ImageTk
import numpy as np
import cv2
from tensorflow.keras.models import load_model


# Resizes and pads a grayscale image to a fixed size while keeping its aspect ratio.
# Useful for standardizing input before feeding it to the model.
def resize_and_pad(img, target_size=(448, 318)):
    img = img.convert("L")
    img.thumbnail(target_size, Image.Resampling.LANCZOS)
    new_img = Image.new("L", target_size)
    paste_x = (target_size[0] - img.size[0]) // 2
    paste_y = (target_size[1] - img.size[1]) // 2
    new_img.paste(img, (paste_x, paste_y))
    return new_img


# Loads an image and applies CLAHE (for contrast enhancement) and Gaussian blur (for denoising).
# Then resizes and normalizes it to be ready for model prediction.
def preprocess_image_noise_clahe(img_path, target_size=(448, 318)):
    try:
        img = Image.open(img_path).convert("L")
        img_array = np.array(img)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        img_array = clahe.apply(img_array)
        img_array = cv2.GaussianBlur(img_array, (3, 3), 0)

        img = Image.fromarray(img_array)
        img = resize_and_pad(img, target_size)

        final_array = np.array(img).astype(np.float32) / 255.0
        final_array = final_array.reshape((1, target_size[1], target_size[0], 1))
        return final_array
    except Exception as e:
        print(f"Eroare la procesarea imaginii {img_path}: {e}")
        return None


# Loads the trained CNN model for lung cancer classification.
model = load_model("lung_cancer_model.h5")


# Maps class names to numerical labels and prepares the inverse mapping for displaying predictions.
label_map = {
  'normal':                   0,
  'adenocarcinoma':           1,
  'large.cell.carcinoma':     2,
  'squamous.cell.carcinoma':  3
}
inv_label_map = {v: k for k, v in label_map.items()}


# Handles image selection, preprocessing, prediction, and GUI update with results.
def predict_image():
    file_path = filedialog.askopenfilename()
    if not file_path:
        return

    img = preprocess_image_noise_clahe(file_path)
    if img is None:
        result_label.config(text="Eroare la procesare imagine")
        return

    print("Forma imaginii după preprocesare:", img.shape)
    pred = model.predict(img)
    print("Predicții brute (softmax):", pred)

    for i, prob in enumerate(pred[0]):
        print(f"{inv_label_map[i]}: {prob:.4f}")

    cls = int(np.argmax(pred))
    class_name = inv_label_map.get(cls, "Necunoscut")

    pil_img = Image.open(file_path)
    pil_img.thumbnail((300, 300))
    tk_img = ImageTk.PhotoImage(pil_img)
    image_label.config(image=tk_img)
    image_label.image = tk_img

    result_label.config(text=f"Clasa prezisă: {class_name}")


# Initializes and sets up the main GUI window.
root = tk.Tk()
root.title("Clasificare cancer pulmonar")
root.geometry("450x600")
root.configure(bg="#f0f4f8")


title_label = Label(root, text="Detectare Cancer Pulmonar", font=("Segoe UI", 16, "bold"), bg="#f0f4f8", fg="#333")
title_label.pack(pady=20)


btn = Button(root, text="Încarcă imagine", command=predict_image, font=("Segoe UI", 11), bg="#4caf50", fg="white", padx=10, pady=5)
btn.pack(pady=10)


img_frame = Frame(root, bg="#ffffff", bd=2, relief="solid")
img_frame.pack(pady=10)
image_label = Label(img_frame, bg="#ffffff")
image_label.pack()


result_label = Label(root, text="", font=("Segoe UI", 13, "bold"), bg="#f0f4f8", fg="#333")
result_label.pack(pady=20)


root.mainloop()
