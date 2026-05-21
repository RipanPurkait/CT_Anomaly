import os
import cv2
import glob
import numpy as np
import warnings

import torch
import torch.nn as nn
import torch.optim as optim

from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
    f1_score
)

warnings.filterwarnings("ignore")

# CONFIG

BASE_PATH="/data/Ripan/CT/data"

BATCH_SIZE=32
EPOCHS=30
IMG_SIZE=224
LR=1e-4
PATIENCE=5

device=torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)

print(f"\nRunning on: {device}")

if device.type=="cuda":

    print(
        f"GPU: {torch.cuda.get_device_name(0)}"
    )

    torch.backends.cudnn.benchmark=True


torch.manual_seed(42)
np.random.seed(42)

if device.type=="cuda":
    torch.cuda.manual_seed_all(42)

# DATASET

class CTDataset(Dataset):

    def __init__(
        self,
        samples,
        transform=None
    ):

        self.samples=samples
        self.transform=transform

        n0=sum(
            1 for _,l in samples
            if l==0
        )

        n1=sum(
            1 for _,l in samples
            if l==1
        )

        print(
            f"Loaded {len(samples)} images"
            f" | Normal={n0}"
            f" | Abnormal={n1}"
        )


    def __len__(self):

        return len(
            self.samples
        )


    def __getitem__(
        self,
        idx
    ):

        path,label=(
            self.samples[idx]
        )

        img=cv2.imread(
            path,
            cv2.IMREAD_COLOR
        )

        if img is None:

            img=np.random.randint(
                0,
                255,
                (
                    IMG_SIZE,
                    IMG_SIZE,
                    3
                ),
                dtype=np.uint8
            )

        else:

            img=cv2.cvtColor(
                img,
                cv2.COLOR_BGR2RGB
            )

            img=cv2.resize(
                img,
                (
                    IMG_SIZE,
                    IMG_SIZE
                )
            )


        if self.transform:

            img=self.transform(
                img
            )


        return (
            img,
            torch.tensor(
                label,
                dtype=torch.float32
            )
        )

# AUGMENTATION

train_tf=transforms.Compose([

    transforms.ToPILImage(),

    transforms.RandomHorizontalFlip(
        p=0.5
    ),

    transforms.RandomRotation(
        degrees=5
    ),

    transforms.RandomAffine(
        degrees=0,
        translate=(0.05,0.05)
    ),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.485,0.456,0.406],
        [0.229,0.224,0.225]
    )

])


val_tf=transforms.Compose([

    transforms.ToPILImage(),

    transforms.ToTensor(),

    transforms.Normalize(
        [0.485,0.456,0.406],
        [0.229,0.224,0.225]
    )

])

# DATA LOADING

def load_data():

    yes=glob.glob(
        os.path.join(
            BASE_PATH,
            "yes",
            "*"
        )
    )

    no=glob.glob(
        os.path.join(
            BASE_PATH,
            "no",
            "*"
        )
    )

    all_data=(
        [(x,1) for x in yes]
        +
        [(x,0) for x in no]
    )

    train,val=train_test_split(

        all_data,

        test_size=0.2,

        random_state=42,

        stratify=[
            l
            for _,l
            in all_data
        ]
    )

    return train,val

# MODEL

def create_model():

    model=models.efficientnet_b0(

        weights=
        models.EfficientNet_B0_Weights.IMAGENET1K_V1
    )

    model.classifier[1]=nn.Linear(
        1280,
        1
    )

    return model.to(
        device
    )

# TRAIN

def main():

    train_samples,val_samples=load_data()

    train_ds=CTDataset(
        train_samples,
        train_tf
    )

    val_ds=CTDataset(
        val_samples,
        val_tf
    )


    train_loader=DataLoader(

        train_ds,

        batch_size=BATCH_SIZE,

        shuffle=True,

        num_workers=4,

        pin_memory=True
    )


    val_loader=DataLoader(

        val_ds,

        batch_size=BATCH_SIZE,

        shuffle=False,

        num_workers=4,

        pin_memory=True
    )


    model=create_model()


    pos=sum(
        1
        for _,l
        in train_samples
        if l==1
    )

    neg=sum(
        1
        for _,l
        in train_samples
        if l==0
    )


    pos_weight=torch.tensor(
        [neg/max(pos,1)]
    ).to(device)


    criterion=nn.BCEWithLogitsLoss(
        pos_weight=pos_weight
    )


    optimizer=optim.AdamW(

        model.parameters(),

        lr=LR,

        weight_decay=1e-4
    )


    scheduler=optim.lr_scheduler.ReduceLROnPlateau(

        optimizer,

        mode="max",

        factor=0.5,

        patience=2
    )


    scaler=torch.cuda.amp.GradScaler()

    best_auc=0
    early_counter=0


    for epoch in range(EPOCHS):

        print(
            f"\nEpoch {epoch+1}/{EPOCHS}"
        )

        # TRAIN

        model.train()

        train_loss=0


        for imgs,labels in train_loader:

            imgs=imgs.to(
                device,
                non_blocking=True
            )

            labels=labels.to(
                device,
                non_blocking=True
            )


            optimizer.zero_grad()


            with torch.cuda.amp.autocast():

                outputs=model(
                    imgs
                ).squeeze()

                loss=criterion(
                    outputs,
                    labels
                )


            scaler.scale(
                loss
            ).backward()

            scaler.step(
                optimizer
            )

            scaler.update()

            train_loss+=loss.item()


        # VALIDATION

        model.eval()

        probs=[]
        labels_all=[]

        with torch.no_grad():

            for imgs,labels in val_loader:

                imgs=imgs.to(device)

                outputs=torch.sigmoid(

                    model(
                        imgs
                    ).squeeze()

                )

                probs.extend(
                    outputs.cpu().numpy()
                )

                labels_all.extend(
                    labels.numpy()
                )


        probs=np.array(probs)
        labels_all=np.array(
            labels_all
        )


        auc=roc_auc_score(
            labels_all,
            probs
        )

        scheduler.step(
            auc
        )

        print(
            f"Loss={train_loss/len(train_loader):.4f}"
        )

        print(
            f"AUC={auc:.4f}"
        )


        if auc>best_auc:

            best_auc=auc

            torch.save(

                model.state_dict(),

                "best_model.pt"
            )

            print(
                "Saved best model"
            )

            early_counter=0

        else:

            early_counter+=1


        if early_counter>=PATIENCE:

            print(
                "\nEarly stopping"
            )

            break


    # FINAL THRESHOLD OPTIMIZATION

    best_thresh=0.5
    best_f1=0

    for t in np.arange(
        0.1,
        0.9,
        0.01
    ):

        pred=(
            probs>=t
        ).astype(int)

        sens=recall_score(
            labels_all,
            pred
        )

        prec=precision_score(
            labels_all,
            pred,
            zero_division=0
        )

        f1=f1_score(
            labels_all,
            pred
        )

        if sens>=0.90 and f1>best_f1:

            best_f1=f1
            best_thresh=t


    if os.path.exists("best_model.pt"):
        best_model_state = torch.load("best_model.pt", map_location=device)
        checkpoint = {
            "model_state_dict": best_model_state,
            "threshold": best_thresh
        }
        torch.save(checkpoint, "best_model.pt")
        print("Saved optimized threshold into best_model.pt")


    pred=(
        probs>=best_thresh
    ).astype(int)


    print("\nFinal Metrics")

    print(
        f"Threshold={best_thresh:.3f}"
    )

    print(
        f"Accuracy={accuracy_score(labels_all,pred):.3f}"
    )

    print(
        f"Precision={precision_score(labels_all,pred):.3f}"
    )

    print(
        f"Sensitivity={recall_score(labels_all,pred):.3f}"
    )

    print(
        f"F1={f1_score(labels_all,pred):.3f}"
    )

    print(
        f"AUC={roc_auc_score(labels_all,probs):.3f}"
    )

    print(
        confusion_matrix(
            labels_all,
            pred
        )
    )


if __name__=="__main__":

    main()