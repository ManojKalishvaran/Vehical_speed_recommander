import cv2
import os
from itertools import zip_longest
import threading
from SL_AI import tts_worker
from SL_AI import object_detection_stream  # your updated generator version
from drowsy import drowsy_detection_stream  # your updated generator version



if __name__ == "__main__":
    # Start TTS thread
    tts_thread = threading.Thread(target=tts_worker, daemon=True)
    tts_thread.start()

    # Paths
    demo_path = os.path.join(os.getcwd(), "video_files_demo", "sample_dashcam")

    # Get frame generators
    object_gen = object_detection_stream(demo_path, show_lane=False)
    drowsy_gen = drowsy_detection_stream()

    # Combine and display frames
    for obj_frame, drowsy_frame in zip_longest(object_gen, drowsy_gen):
        if obj_frame is None or drowsy_frame is None:
            break

        # Resize to same height
        height = 480
        obj_frame = cv2.resize(obj_frame, (640, height))
        drowsy_frame = cv2.resize(drowsy_frame, (640, height))

        combined = cv2.hconcat([obj_frame, drowsy_frame])
        cv2.imshow("Combined View - Object + Drowsiness Detection", combined)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()
