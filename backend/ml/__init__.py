# Machine-learning sandboxes. The ONLY sanctioned production import is
# backend/recognition/detr_runtime.py pulling detr_gesture's model.py and
# config.py (pure torch modules) to serve exported bundles behind the
# ENABLE_DETR_GESTURE_ENGINE / ENABLE_FRAME_INFERENCE flags -- that
# integration shipped with its privacy review (consent UI + /privacy
# update). Everything else here (cv2 capture scripts, training,
# evaluation, realtime preview) is local tooling and must never be
# imported by main.py or routers/.
