import time
import random
import numpy as np
import torch
import torch.nn as nn
import timm
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
TRAIN_LIMIT = 1000
VAL_LIMIT = 300
TEST_LIMIT = 500

IMG_SIZE = 224
BATCH_SIZE = 16
MLP_ITER = 100
FINETUNE_EPOCHS = 1
LAST_BLOCK_COUNT = 2

DO_FINE_TUNING = True
SEED = 42
CLASS_COUNT = 10

MODEL_LIST = {
    "ViT": "vit_tiny_patch16_224",
    "Swin": "swin_tiny_patch4_window7_224"
}

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"
]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_fashion_data():
    img_trans = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.Grayscale(num_output_channels=3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    train_full = datasets.FashionMNIST(root="data", train=True, download=True, transform=img_trans)
    test_full = datasets.FashionMNIST(root="data", train=False, download=True, transform=img_trans)

    gen = torch.Generator().manual_seed(SEED)

    train_order = torch.randperm(len(train_full), generator=gen).tolist()
    test_order = torch.randperm(len(test_full), generator=gen).tolist()

    train_ids = train_order[:TRAIN_LIMIT]
    val_ids = train_order[TRAIN_LIMIT:TRAIN_LIMIT + VAL_LIMIT]
    test_ids = test_order[:TEST_LIMIT]

    train_data = Subset(train_full, train_ids)
    val_data = Subset(train_full, val_ids)
    test_data = Subset(test_full, test_ids)

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=False)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False)

    print("Veri seti yüklendi")
    print("Train:", len(train_data), "Val:", len(val_data), "Test:", len(test_data))
    return train_loader, val_loader, test_loader


def make_feature_model(model_name, device):
    model_code = MODEL_LIST[model_name]
    model = timm.create_model(model_code, pretrained=True, num_classes=0)
    model.to(device)
    model.eval()
    return model


def extract_features(model, loader, device):
    all_features = []
    all_labels = []

    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            features = model(images)

            if features.ndim > 2:
                features = torch.flatten(features, start_dim=1)

            all_features.append(features.cpu().numpy())
            all_labels.append(labels.numpy())

    all_features = np.concatenate(all_features, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)
    return all_features, all_labels


def scale_features(train_features, test_features):
    scaler = StandardScaler()
    train_scaled = scaler.fit_transform(train_features)
    test_scaled = scaler.transform(test_features)
    return train_scaled, test_scaled


def train_mlp(experiment_name, train_x, train_y, test_x, test_y):
    print("\nDeney:", experiment_name)

    mlp = MLPClassifier(
        hidden_layer_sizes=(256, 128),
        activation="relu",
        solver="adam",
        batch_size=BATCH_SIZE,
        max_iter=MLP_ITER,
        random_state=SEED
    )

    start = time.time()
    mlp.fit(train_x, train_y)
    minute = (time.time() - start) / 60

    pred = mlp.predict(test_x)

    acc = accuracy_score(test_y, pred)
    pre = precision_score(test_y, pred, average="macro", zero_division=0)
    rec = recall_score(test_y, pred, average="macro", zero_division=0)
    f1 = f1_score(test_y, pred, average="macro", zero_division=0)

    print("Accuracy:", round(acc, 4))
    print("Precision:", round(pre, 4))
    print("Recall:", round(rec, 4))
    print("F1-score:", round(f1, 4))

    return {
        "experiment": experiment_name,
        "accuracy": acc,
        "precision": pre,
        "recall": rec,
        "f1": f1,
        "time": minute
    }


def concat_fusion(feature_box, model_names, part):
    feature_list = []
    for name in model_names:
        feature_list.append(feature_box[name][part])
    return np.concatenate(feature_list, axis=1)


def weighted_fusion(feature_box, model_names, part):
    min_dim = min(feature_box[name][part].shape[1] for name in model_names)
    weights = [1.0 / len(model_names)] * len(model_names)

    fused = np.zeros((feature_box[model_names[0]][part].shape[0], min_dim))

    for weight, name in zip(weights, model_names):
        data = feature_box[name][part]
        data = data[:, :min_dim]
        fused = fused + weight * data

    return fused


def make_finetune_model(model_name, device):
    model_code = MODEL_LIST[model_name]
    model = timm.create_model(model_code, pretrained=True, num_classes=CLASS_COUNT)

    for param in model.parameters():
        param.requires_grad = False

    # ViT modellerinde son transformer bloklarını açıyorum
    if hasattr(model, "blocks"):
        for block in model.blocks[-LAST_BLOCK_COUNT:]:
            for param in block.parameters():
                param.requires_grad = True

    # Swin modelinde son layer açılıyor
    if hasattr(model, "layers"):
        for param in model.layers[-1].parameters():
            param.requires_grad = True

    for name, param in model.named_parameters():
        if "head" in name or "classifier" in name:
            param.requires_grad = True

    model.to(device)
    return model


def test_torch_model(model, loader, device):
    real_labels = []
    pred_labels = []

    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            pred = torch.argmax(outputs, dim=1).cpu().numpy()
            pred_labels.extend(pred)
            real_labels.extend(labels.numpy())

    acc = accuracy_score(real_labels, pred_labels)
    pre = precision_score(real_labels, pred_labels, average="macro", zero_division=0)
    rec = recall_score(real_labels, pred_labels, average="macro", zero_division=0)
    f1 = f1_score(real_labels, pred_labels, average="macro", zero_division=0)
    return acc, pre, rec, f1


def train_finetune(model_name, train_loader, val_loader, test_loader, device):
    print("\nFine-tuning:", model_name)

    model = make_finetune_model(model_name, device)
    loss_func = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=0.0001)

    start = time.time()

    for epoch in range(FINETUNE_EPOCHS):
        model.train()
        total_loss = 0
        total_true = 0
        total_count = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = loss_func(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            pred = torch.argmax(outputs, dim=1)
            total_true += (pred == labels).sum().item()
            total_count += labels.size(0)

        train_acc = total_true / total_count
        val_acc, _, _, _ = test_torch_model(model, val_loader, device)
        print("Epoch", epoch + 1, "Loss:", round(total_loss / total_count, 4), "Train Acc:", round(train_acc, 4), "Val Acc:", round(val_acc, 4))

    minute = (time.time() - start) / 60
    acc, pre, rec, f1 = test_torch_model(model, test_loader, device)

    print("Accuracy:", round(acc, 4))
    print("Precision:", round(pre, 4))
    print("Recall:", round(rec, 4))
    print("F1-score:", round(f1, 4))

    return {
        "experiment": "FineTuning_" + model_name,
        "accuracy": acc,
        "precision": pre,
        "recall": rec,
        "f1": f1,
        "time": minute
    }


def print_results(result_list):
    result_list = sorted(result_list, key=lambda x: x["f1"], reverse=True)

    print("\nSONUÇ TABLOSU")
    print("-" * 88)
    print(f"{'Deney':45s} {'Acc':>8s} {'Prec':>8s} {'Recall':>8s} {'F1':>8s} {'Süre':>8s}")
    print("-" * 88)

    for row in result_list:
        print(f"{row['experiment']:45s} {row['accuracy']:8.4f} {row['precision']:8.4f} {row['recall']:8.4f} {row['f1']:8.4f} {row['time']:8.2f}")


def run_project():
    set_seed(SEED)
    device = torch.device("cpu")

    train_loader, val_loader, test_loader = load_fashion_data()
    feature_box = {}
    result_list = []
    train_y = None
    test_y = None

    for model_name in MODEL_LIST:
        print("\n", model_name, "için feature extraction başladı")
        model = make_feature_model(model_name, device)

        start = time.time()
        train_f, train_y = extract_features(model, train_loader, device)
        test_f, test_y = extract_features(model, test_loader, device)
        minute = (time.time() - start) / 60

        train_f, test_f = scale_features(train_f, test_f)
        feature_box[model_name] = {"train": train_f, "test": test_f}

        print(model_name, "feature boyutu:", train_f.shape[1])
        print("Geçen süre:", round(minute, 2), "dakika")

    for model_name in MODEL_LIST:
        result_list.append(train_mlp(
            "Single_" + model_name,
            feature_box[model_name]["train"],
            train_y,
            feature_box[model_name]["test"],
            test_y
        ))

    selected_models = list(MODEL_LIST.keys())

    train_concat = concat_fusion(feature_box, selected_models, "train")
    test_concat = concat_fusion(feature_box, selected_models, "test")
    result_list.append(train_mlp(
        "Concat_ViT_Swin",
        train_concat,
        train_y,
        test_concat,
        test_y
    ))

    train_weighted = weighted_fusion(feature_box, selected_models, "train")
    test_weighted = weighted_fusion(feature_box, selected_models, "test")
    result_list.append(train_mlp(
        "Weighted_ViT_Swin",
        train_weighted,
        train_y,
        test_weighted,
        test_y
    ))

    if DO_FINE_TUNING:
        for model_name in MODEL_LIST:
            result_list.append(train_finetune(
                model_name,
                train_loader,
                val_loader,
                test_loader,
                device
            ))

    print_results(result_list)


if __name__ == "__main__":
    run_project()
