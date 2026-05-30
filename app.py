import gradio as gr
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import cv2
import numpy as np
import traceback

# -------------------- 加载模型 --------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.efficientnet_b0(weights=None)
model.classifier[1] = nn.Linear(1280, 2)
model.load_state_dict(torch.load("vision_model.pth", map_location=device))
model.eval()
model.to(device)

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

labels = {0: "AI伪造 (Deepfake)", 1: "真实人脸"}
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

def detect_face(image_pil):
    """返回裁剪后的人脸，若未检测到则返回None"""
    try:
        img = np.array(image_pil)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(100, 100))
        if len(faces) > 0:
            x, y, w, h = faces[0]
            return Image.fromarray(img[y:y+h, x:x+w])
        return None
    except:
        return None

def predict(image):
    if image is None:
        return "⚠️ 未接收到图片，请重新上传或拍照"
    
    face = detect_face(image)
    if face is None:
        return "⚠️ 未检测到清晰的人脸，请上传一张正面人脸照片"
    
    try:
        img_tensor = transform(face).unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = model(img_tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)[0]
            fake_prob = probs[0].item()
            real_prob = probs[1].item()
            _, pred = torch.max(outputs, 1)
        
        pred_label = labels[pred.item()]
        confidence = real_prob if pred_label == "真实人脸" else fake_prob
        
        return f"检测结果：{pred_label}\n模型置信度：{confidence:.1%}"
    
    except Exception as e:
        print("预测出错:", e)
        traceback.print_exc()
        return "⚠️ 检测失败，请重试"

description = """
# Deepfake 人脸检测器

基于 **EfficientNet-B0** 模型，在 Celeb-DF 数据集上训练，能准确区分真实人脸与 AI 生成的人脸。

**注意**：
- 本模型仅适用于检测**人脸图像**，请确保上传的图片包含清晰正面人脸。
- 对于非人脸图像（如动物、风景），系统会提示未检测到人脸。
- 对于用未知AI算法生成的假脸，检测准确率可能下降。
"""

iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil", label="上传或拍摄人脸图片"),
    outputs=gr.Text(label="检测结果"),
    title="Deepfake Detector",
    description=description,
    theme="soft"
)

if __name__ == "__main__":
    iface.launch(server_name="127.0.0.1", server_port=7860)