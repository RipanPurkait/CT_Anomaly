import os
import cv2
import glob
import random
import warnings
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from torchvision import transforms, models

warnings.filterwarnings('ignore')


# CONFIG

BASE_PATH = '/data/Ripan/CT/data'
MODEL_PATH = 'best_model.pt'
NUM_SAMPLES = 10
IMG_SIZE = 224

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Running on: {device}")

if device.type == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")




def load_model(path):

    model = models.efficientnet_b0(weights=None)

    # Match training architecture
    model.classifier[1] = nn.Linear(1280, 1)

    try:
        checkpoint = torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location=device)

    # Check if checkpoint is a dictionary containing the model_state_dict
    if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        threshold = checkpoint.get('threshold', 0.5)
    else:
        # Fallback for direct state_dict
        model.load_state_dict(checkpoint)
        threshold = 0.5

    model = model.to(device)
    model.eval()

    return model, threshold


# INFERENCE TRANSFORM

infer_tf = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485,0.456,0.406],
        [0.229,0.224,0.225]
    )
])




# GRADCAM

class GradCAM:

    def __init__(self, model, target_layer):

        self.model=model
        self.activations=None
        self.gradients=None

        self.fwd=target_layer.register_forward_hook(
            self.save_activation
        )

        self.bwd=target_layer.register_full_backward_hook(
            self.save_gradient
        )

    def save_activation(self,module,input,output):
        self.activations=output.detach()

    def save_gradient(self,module,grad_input,grad_output):
        self.gradients=grad_output[0].detach()

    def __call__(self,x):

        self.model.zero_grad()

        out=self.model(x)

        if out.dim()==1:
            out=out.unsqueeze(0)

        out[0,0].backward()

        gradients=self.gradients.cpu().numpy()[0]
        activations=self.activations.cpu().numpy()[0]

        weights=np.mean(
            gradients,
            axis=(1,2)
        )

        cam=np.zeros(
            activations.shape[1:],
            dtype=np.float32
        )

        for i,w in enumerate(weights):
            cam+=w*activations[i]

        cam=np.maximum(cam,0)

        cam=cam/(cam.max()+1e-8)

        cam=cv2.resize(
            cam,
            (IMG_SIZE,IMG_SIZE)
        )

        return cam

    def close(self):
        self.fwd.remove()
        self.bwd.remove()




# MAIN

def main():

    if not os.path.exists(MODEL_PATH):
        print("Model not found")
        return

    model, threshold = load_model(MODEL_PATH)

    print(
        f"\nModel Loaded"
    )

    print(
        f"Threshold={threshold:.3f}"
    )


    gradcam=GradCAM(
        model,
        model.features[-1]
    )


    yes_imgs=glob.glob(
        os.path.join(
            BASE_PATH,
            'yes',
            '*'
        )
    )

    no_imgs=glob.glob(
        os.path.join(
            BASE_PATH,
            'no',
            '*'
        )
    )


    print(
        f"\nFound:"
    )

    print(
        f"Abnormal={len(yes_imgs)}"
    )

    print(
        f"Normal={len(no_imgs)}"
    )


    samples=[]

    if len(yes_imgs)>0:

        samples.extend([
            (x,1)
            for x in random.sample(
                yes_imgs,
                min(5,len(yes_imgs))
            )
        ])


    if len(no_imgs)>0:

        samples.extend([
            (x,0)
            for x in random.sample(
                no_imgs,
                min(5,len(no_imgs))
            )
        ])


    random.shuffle(samples)

    samples=samples[:NUM_SAMPLES]

    results=[]


    for path,true_label in samples:

        img=cv2.imread(path)

        if img is None:
            continue


        img=cv2.cvtColor(
            img,
            cv2.COLOR_BGR2RGB
        )


        tensor=infer_tf(
            img
        ).unsqueeze(0).to(device)


        with torch.no_grad():

            prob=torch.sigmoid(
                model(
                    tensor
                )
            ).item()


        pred=1 if prob>=threshold else 0


        results.append({

            "name":os.path.basename(path),
            "true":true_label,
            "pred":pred,
            "prob":prob,
            "tensor":tensor

        })


    print("\nPredictions\n")

    for r in results:

        status="[OK]" if r["true"]==r["pred"] else "[FAIL]"

        print(
            f"{status} "
            f"{r['name']} | "
            f"True:{'Abn' if r['true'] else 'Nor'} | "
            f"Pred:{'Abn' if r['pred'] else 'Nor'} | "
            f"Conf:{r['prob']:.3f}"
        )


    n=len(results)

    fig,axes=plt.subplots(
        n,
        3,
        figsize=(12,4*n)
    )

    if n==1:
        axes=np.expand_dims(
            axes,
            axis=0
        )


    for i,r in enumerate(results):

        img=r["tensor"].squeeze().cpu().numpy()

        img=np.transpose(
            img,
            (1,2,0)
        )

        img=img*np.array(
            [0.229,0.224,0.225]
        )+np.array(
            [0.485,0.456,0.406]
        )

        img=np.clip(
            img,
            0,
            1
        )


        cam=gradcam(
            r["tensor"]
        )

        cam=cv2.resize(
            cam,
            (
                img.shape[1],
                img.shape[0]
            )
        )


        heatmap=np.uint8(
            255*cam
        )

        heatmap=cv2.applyColorMap(
            heatmap,
            cv2.COLORMAP_JET
        )

        heatmap=cv2.cvtColor(
            heatmap,
            cv2.COLOR_BGR2RGB
        )


        img_uint=(img*255).astype(
            np.uint8
        )

        overlay=cv2.addWeighted(
            img_uint,
            0.6,
            heatmap,
            0.4,
            0
        )


        axes[i,0].imshow(img)

        axes[i,0].set_title(
            f"True:{'Abn' if r['true'] else 'Nor'}\n"
            f"Pred:{'Abn' if r['pred'] else 'Nor'}\n"
            f"Conf:{r['prob']:.2f}"
        )

        axes[i,0].axis('off')


        axes[i,1].imshow(
            cam,
            cmap='jet'
        )

        axes[i,1].set_title(
            "GradCAM"
        )

        axes[i,1].axis('off')


        axes[i,2].imshow(
            overlay
        )

        axes[i,2].set_title(
            "Overlay"
        )

        axes[i,2].axis('off')


    plt.tight_layout()

    plt.savefig(
        "quick_predictions.png",
        dpi=150
    )

    plt.show()

    print(
        "\nSaved quick_predictions.png"
    )

    gradcam.close()


if __name__=="__main__":
    main()