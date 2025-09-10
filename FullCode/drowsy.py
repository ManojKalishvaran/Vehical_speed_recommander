import cv2
import dlib
import numpy as np
from scipy.spatial import distance
import subprocess
import glob
import os
import threading
from playsound import playsound
import platform
import winsound  # For Windows sound

# Path for the audio file
audio_path = glob.glob(f"{os.getcwd()}/*.wav")

print(f"{audio_path = }")
# Load the pre-trained face detector and facial landmark predictor
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor('shape_predictor_68_face_landmarks.dat')  # Download this file separately

# Create a lock to ensure the sound thread runs only once
sound_thread = None
sound_playing = False


# Function to play sound based on the operating system
def play_sound(sound_path):
    global sound_playing
    if platform.system() == "Darwin":  # macOS
        subprocess.call(["afplay", sound_path])
    elif platform.system() == "Windows":  # Windows
        winsound.PlaySound(sound_path, winsound.SND_FILENAME)
    else:  # Linux or others
        playsound(sound_path)  # playsound works on Linux and others
    sound_playing = False  # Reset flag when sound finishes


# def play_sound(sound_path):
#     global sound_playing
#     playsound(sound_path)
#     # print("aaaaaaaaaaaaaaaaaaaa")
#     sound_playing = False


def start_sound_thread():
    global sound_thread, sound_playing
    if not sound_playing:
        sound_playing = True
        sound_thread = threading.Thread(target=play_sound, args=(audio_path[0],))
        sound_thread.start()

def eye_aspect_ratio(eye):
    # Compute the euclidean distances between the two sets of vertical eye landmarks (x, y)-coordinates
    A = distance.euclidean(eye[1], eye[5])
    B = distance.euclidean(eye[2], eye[4])

    # Compute the euclidean distance between the horizontal eye landmark (x, y)-coordinates
    C = distance.euclidean(eye[0], eye[3])

    # Compute the eye aspect ratio
    ear = (A + B) / (2.0 * C)
    return ear

# Indices for the left and right eyes from the 68 facial landmarks
LEFT_EYE = list(range(36, 42))
RIGHT_EYE = list(range(42, 48))

# Eye Aspect Ratio threshold and consecutive frames
EAR_THRESHOLD = 0.20
CONSECUTIVE_FRAMES = 23

def drowsy():
    # Initialize the frame counter
    counter = 0

    # Start the video stream
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()

        print(f"{ret}")

        if not ret:
            print("No camera detected")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray)

        for face in faces:
            landmarks = predictor(gray, face)
            landmarks = np.array([[p.x, p.y] for p in landmarks.parts()])

            left_eye = landmarks[LEFT_EYE]
            right_eye = landmarks[RIGHT_EYE]

            left_ear = eye_aspect_ratio(left_eye)
            right_ear = eye_aspect_ratio(right_eye)

            ear = (left_ear + right_ear) / 2.0

            # Draw eyes
            for (x, y) in np.concatenate((left_eye, right_eye)):
                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

            # Check if EAR is below the threshold
            if ear < EAR_THRESHOLD:
                counter += 1
                if counter >= CONSECUTIVE_FRAMES:
                    cv2.putText(frame, "DROWSINESS ALERT!", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 4)
                    # Start sound thread to play alert sound if not already playing
                    start_sound_thread()
            else:
                counter = 0

        cv2.imshow("Driver Drowsiness Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    # for _ in range(5):
    #     cv2.waitKey(1)


def drowsy_detection_stream():
    counter = 0
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("No camera detected")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = detector(gray)

        for face in faces:
            landmarks = predictor(gray, face)
            landmarks = np.array([[p.x, p.y] for p in landmarks.parts()])

            left_eye = landmarks[LEFT_EYE]
            right_eye = landmarks[RIGHT_EYE]

            left_ear = eye_aspect_ratio(left_eye)
            right_ear = eye_aspect_ratio(right_eye)
            ear = (left_ear + right_ear) / 2.0

            # Draw eyes
            for (x, y) in np.concatenate((left_eye, right_eye)):
                cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

            if ear < EAR_THRESHOLD:
                counter += 1
                if counter >= CONSECUTIVE_FRAMES:
                    cv2.putText(frame, "DROWSINESS ALERT!", (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 255), 4)
                    start_sound_thread()
            else:
                counter = 0

        yield frame  # 👈 Instead of showing, yield the processed frame

    cap.release()


if __name__ == "__main__":
    drowsy()