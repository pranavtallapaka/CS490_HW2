import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import json
import os
from typing import List, Dict, Union
from transformers import BertTokenizer, BertModel
from tqdm import tqdm
import matplotlib.pyplot as plt


# --- Utility: Data Loader ---
def get_data(path: str) -> List[Dict[str, Union[str, int]]]:
    data = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data


# --- Dataset Class ---
class SarcasmDataset(Dataset):
    def __init__(self, data: List[Dict], tokenizer: BertTokenizer, max_length: int = 128):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        example = self.data[index]
        text = example["headline"]
        label = example["is_sarcastic"]

        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_attention_mask=True,
            return_tensors='pt'
        )

        input_ids = encoding['input_ids'].flatten()
        attention_mask = encoding['attention_mask'].flatten()
        label_tensor = torch.tensor([label], dtype=torch.long)

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'label': label_tensor
        }


# --- Model Class ---
class SarcasmBERT(nn.Module):
    def __init__(self):
        super(SarcasmBERT, self).__init__()
        self.bert = BertModel.from_pretrained('bert-base-uncased')
        self.classifier = nn.Linear(self.bert.config.hidden_size, 2)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        cls_representation = outputs.last_hidden_state[:, 0, :]
        logits = self.classifier(cls_representation)
        return logits


# --- Training Loop ---
def train_loop(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    lr: float,
    epochs: int
) -> List[float]:

    optimizer = optim.AdamW(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    model.to(device)
    model.train()

    loss_history = []  # record loss per gradient step

    for epoch in range(epochs):
        for batch in tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}"):

            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['label'].to(device).squeeze()

            optimizer.zero_grad()

            logits = model(input_ids, attention_mask)
            loss = criterion(logits, labels)

            loss.backward()
            optimizer.step()

            loss_history.append(loss.item())

        print(f"Epoch {epoch+1}/{epochs} complete.")

    return loss_history


# --- Main Execution ---
if __name__ == "__main__":

    # Device selection
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"Using device: {device}")

    # 1. Load Data
    train_data = get_data('train.jsonl')
    valid_data = get_data('valid.jsonl')

    # 2. Tokenizer & Dataset
    print("Initializing Tokenizer...")
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

    train_dataset = SarcasmDataset(train_data, tokenizer)
    valid_dataset = SarcasmDataset(valid_data, tokenizer)

    batch_size = 8

    # DO NOT CHANGE
    if int(os.environ.get("GS_TESTING_BATCH_SIZE", "0")) > 0:
        batch_size = int(os.environ["GS_TESTING_BATCH_SIZE"])
    # END DO NOT CHANGE

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)

    # 3. Model
    model = SarcasmBERT()

    # 4. Training
    # DO NOT CHANGE
    is_testing = os.environ.get("GS_TESTING", "0") == "1"
    checkpoint_path = "checkpoint.pt"

    if is_testing:
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        model.to(device)
    else:
        print("Starting Training...")

        lr = 2e-5
        epochs = 3

        loss_history = train_loop(model, train_loader, device, lr, epochs)

        torch.save(model.state_dict(), checkpoint_path)
        print(f"Model checkpoint saved to {checkpoint_path}")
    # END DO NOT CHANGE


    """
        YOUR ADDITIONAL CODE BELOW (DO NOT DELETE THIS COMMENT)
    """

    if not is_testing:

        # Save loss history for comparison
        np.save("loss_bert.npy", np.array(loss_history))
        print("Saved loss_bert.npy")

        # Plot BERT loss curve
        plt.figure(figsize=(8, 5))
        plt.plot(loss_history)
        plt.xlabel("Gradient Update Step")
        plt.ylabel("Training Loss")
        plt.title("BERT Loss Curve")
        plt.grid(True)

        plt.tight_layout()
        plt.savefig("bert_loss_curve.png")
        print("Saved bert_loss_curve.png")
        plt.show()