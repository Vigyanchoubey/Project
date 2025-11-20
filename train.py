# -*- coding: utf-8 -*-

import tkinter as tk
from tkinter import ttk
import cv2, os, csv, time, datetime
import numpy as np
from PIL import Image, ImageTk
import pandas as pd

# ---------- Ensure Required Folders Exist ----------
folders = [
    "TrainingImage",
    "TrainingImageLabel",
    "StudentDetails",
    "Attendance",
    "ImagesUnknown"
]
for f in folders:
    if not os.path.exists(f):
        os.makedirs(f)

# ---------- Main Window ----------
window = tk.Tk()
window.title("Attendance System")
window.state('zoomed')

# Responsive Grid
for i in range(10):
    window.grid_rowconfigure(i, weight=1)
for i in range(6):
    window.grid_columnconfigure(i, weight=1)

# ---------- Labels ----------
title_label = tk.Label(window, text="Face Based Attendance",
                       fg="black", font=('times', 30, 'italic bold underline'))
title_label.grid(row=0, column=0, columnspan=6, pady=10)

dev_label = tk.Label(window, text="Developed by Vigyan", fg="red",
                     font=('times', 15, 'italic bold underline'))
dev_label.grid(row=1, column=0, columnspan=6, sticky="w", padx=20)

lbl_id = tk.Label(window, text="Enter ID", fg="red", font=('times', 15, 'bold'))
lbl_id.grid(row=2, column=1, sticky="e", padx=10)
txt_id = tk.Entry(window, fg="red", font=('times', 15, 'bold'))
txt_id.grid(row=2, column=2, sticky="w")

lbl_name = tk.Label(window, text="Enter Name", fg="red", font=('times', 15, 'bold'))
lbl_name.grid(row=3, column=1, sticky="e", padx=10)
txt_name = tk.Entry(window, fg="red", font=('times', 15, 'bold'))
txt_name.grid(row=3, column=2, sticky="w")

lbl_notif = tk.Label(window, text="Notification:", fg="red",
                     font=('times', 15, 'bold underline'))
lbl_notif.grid(row=4, column=1, sticky="e")
message = tk.Label(window, text="", fg="red", font=('times', 15, 'bold'))
message.grid(row=4, column=2, sticky="w")

lbl_attendance = tk.Label(window, text="Attendance:", fg="red",
                           font=('times', 15, 'bold underline'))
lbl_attendance.grid(row=6, column=1, sticky="e")
message2 = tk.Label(window, text="", fg="red", font=('times', 15, 'bold'),
                    anchor="nw", justify="left")
message2.grid(row=6, column=2, columnspan=3, sticky="nsew")

# ---------- Helper Functions ----------
def is_number(s):
    try:
        float(s)
        return True
    except ValueError:
        return False

# ---------- Take Images ----------
def TakeImages():
    Id = txt_id.get().strip()
    name = txt_name.get().strip()

    if not (is_number(Id) and name.replace(" ", "").isalpha()):
        message.configure(text="Enter numeric ID and alphabetic Name")
        return

    cam = cv2.VideoCapture(0)
    detector = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
    sampleNum = 0

    while True:
        ret, img = cam.read()
        if not ret:
            continue

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        faces = detector.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            sampleNum += 1
            cv2.imwrite(f"TrainingImage/{name}.{Id}.{sampleNum}.jpg", gray[y:y + h, x:x + w])
            cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 2)
            cv2.imshow("Capturing Faces", img)

        if cv2.waitKey(100) & 0xFF == ord('q'):
            break
        elif sampleNum >= 60:
            break

    cam.release()
    cv2.destroyAllWindows()

    # Save to CSV with header protection
    csv_path = "StudentDetails/StudentDetails.csv"
    file_exists = os.path.isfile(csv_path)

    with open(csv_path, 'a+', newline='') as csvFile:
        writer = csv.writer(csvFile)
        if not file_exists:
            writer.writerow(["Id", "Name"])
        writer.writerow([Id, name])

    message.configure(text=f"Images Saved for ID: {Id}, Name: {name}")

# ---------- Train Images ----------
def getImagesAndLabels(path):
    imagePaths = [os.path.join(path, f) for f in os.listdir(path)]
    faces = []
    Ids = []

    for imagePath in imagePaths:
        pilImage = Image.open(imagePath).convert('L')
        imageNp = np.array(pilImage, 'uint8')
        Id = int(imagePath.split(".")[1])
        faces.append(imageNp)
        Ids.append(Id)

    return faces, Ids


def TrainImages():
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    faces, Ids = getImagesAndLabels("TrainingImage")

    if len(faces) == 0:
        message.configure(text="No images found for training!")
        return

    recognizer.train(faces, np.array(Ids))
    recognizer.save("TrainingImageLabel/Trainner.yml")
    message.configure(text="Training Completed Successfully")

# ---------- Track Images ----------
def TrackImages():
    recog_path = "TrainingImageLabel/Trainner.yml"

    if not os.path.exists(recog_path):
        message.configure(text="Please train images first!")
        return

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(recog_path)

    faceCascade = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")

    df = pd.read_csv("StudentDetails/StudentDetails.csv", dtype={'Id': int})
    df = df.drop_duplicates(subset=["Id"], keep="last")  # Prevent duplicate entries

    col_names = ['Id', 'Name', 'Date', 'Time']
    attendance = pd.DataFrame(columns=col_names)

    cam = cv2.VideoCapture(0)
    font = cv2.FONT_HERSHEY_SIMPLEX

    def process_frame():
        ret, frame = cam.read()
        if not ret:
            window.after(10, process_frame)
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = faceCascade.detectMultiScale(gray, 1.2, 5)

        for (x, y, w, h) in faces:
            Id, conf = recognizer.predict(gray[y:y + h, x:x + w])

            ts = time.time()
            date = datetime.datetime.fromtimestamp(ts).strftime('%d-%m-%Y')
            timeStamp = datetime.datetime.fromtimestamp(ts).strftime('%H:%M:%S')

            if conf < 65:  # Adjusted threshold
                matched = df.loc[df['Id'] == Id]

                if not matched.empty:
                    name = matched['Name'].values[0]
                    display_text = f"{Id} - {name}"

                    if not ((attendance['Id'] == Id) & (attendance['Date'] == date)).any():
                        attendance.loc[len(attendance)] = [Id, name, date, timeStamp]
                        attendance.to_csv(f"Attendance/Attendance_{date}.csv", index=False)
                else:
                    display_text = "Unknown"
            else:
                display_text = "Unknown"
                unknown_img_no = len(os.listdir("ImagesUnknown")) + 1
                cv2.imwrite(f"ImagesUnknown/Image{unknown_img_no}.jpg", frame[y:y + h, x:x + w])

            cv2.putText(frame, display_text, (x, y + h + 20), font, 1, (255, 255, 255), 2)

        message2.configure(text=attendance.to_string(index=False))

        cv2.imshow("Face Attendance", frame)
        if cv2.waitKey(1) & 0xFF != ord('q'):
            window.after(10, process_frame)
        else:
            cam.release()
            cv2.destroyAllWindows()

    process_frame()

# ---------- Buttons ----------
take_img_btn = tk.Button(window, text="Take Images", command=TakeImages,
                         fg="green", font=('times', 15, 'bold'))
take_img_btn.grid(row=5, column=1, padx=10, pady=10)

train_img_btn = tk.Button(window, text="Train Images", command=TrainImages,
                          fg="yellow", font=('times', 15, 'bold'))
train_img_btn.grid(row=5, column=2, padx=10, pady=10)

track_img_btn = tk.Button(window, text="Track Images", command=TrackImages,
                          fg="blue", font=('times', 15, 'bold'))
track_img_btn.grid(row=5, column=3, padx=10, pady=10)

quit_btn = tk.Button(window, text="Quit", command=window.destroy,
                     fg="red", font=('times', 15, 'bold'))
quit_btn.grid(row=5, column=4, padx=10, pady=10)

window.mainloop()
