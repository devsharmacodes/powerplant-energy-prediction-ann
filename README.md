# ⚡ Power Plant Energy Output Prediction — ANN with PyTorch

ANN regression model built with PyTorch to predict electrical power output of a Combined Cycle Power Plant using temperature, vacuum, pressure, and humidity as inputs. Achieves **R² of 0.9335**.

---

## 📌 Problem Statement

Predict the net hourly electrical energy output (PE) of a Combined Cycle Power Plant based on 4 ambient sensor readings. Accurate energy output prediction helps optimize plant operations and reduce costs.

---

## 📊 Dataset

**Combined Cycle Power Plant (CCPP) Dataset**

| Feature | Description |
|--------|-------------|
| AT | Ambient Temperature (°C) |
| V | Exhaust Vacuum (cm Hg) |
| AP | Ambient Pressure (millibar) |
| RH | Relative Humidity (%) |
| **PE** | **Net Electrical Output (MW) — Target** |

- Total samples: **9,568**
- Train / Test split: **80% / 20%**
- Preprocessing: `StandardScaler` applied to all input features

---

## 🏗️ Model Architecture

```
Input Layer     →  4 neurons  (ℝ⁴)
Hidden Layer 1  →  6 neurons  + ReLU
Hidden Layer 2  →  6 neurons  + ReLU
Output Layer    →  1 neuron   (ℝ¹)
```

Built using `nn.Sequential` inside a custom `nn.Module` class (`PowerPlant`).

![Architecture](architecture.png)

---

## ⚙️ Training Setup

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam (default lr) |
| Loss Function | MSELoss |
| Epochs | 100 |
| Batch Size | 32 |
| Best Model Saving | `torch.save()` on lowest val loss |

---

## 📉 Training Curve

Loss converged rapidly from ~200,000 → ~20 within the first 20 epochs. Train and validation loss tracked closely throughout — no overfitting observed.

![Loss Curve](loss_curve.png)

---

## ✅ Results

| Metric | Value |
|--------|-------|
| Training MSE | 20.81 |
| Testing MSE | 19.03 |
| R² Score | **0.9335** |

Sample predictions vs actual values:

| # | Predicted | Actual |
|---|-----------|--------|
| 0 | 435.19 | 433.27 |
| 1 | 436.79 | 438.16 |
| 2 | 461.07 | 458.42 |
| 3 | 476.08 | 480.82 |
| 4 | 435.08 | 441.41 |

---

## 🗂️ Project Structure

```
powerplant-energy-prediction-ann/
│
├── ANN_Model.ipynb         # Main notebook (EDA, training, evaluation)
├── best_model.pt           # Saved best model weights
├── requirements.txt        # Dependencies
└── README.md
```

---

## 🚀 How to Run

**1. Clone the repository**
```bash
git clone https://github.com/your-username/powerplant-energy-prediction-ann.git
cd powerplant-energy-prediction-ann
```

**2. Install dependencies**
```bash
pip install -r requirements.txt
```

**3. Run the notebook**
```bash
jupyter notebook ANN_Model.ipynb
```

---

## 📦 Requirements

```
torch
pandas
numpy
scikit-learn
matplotlib
jupyter
```

---

## 🔮 Future Improvements

- [ ] Experiment with deeper architectures (3–4 hidden layers)
- [ ] Add Dropout regularization
- [ ] Try learning rate scheduling
- [ ] Deploy as a FastAPI prediction endpoint
- [ ] Hyperparameter tuning with Optuna

---

## 👤 Author

**Aryan**
- GitHub: [devsharmacodes](https://github.com/devsharmacodes)
- LinkedIn: [Aryan Dev](www.linkedin.com/in/aryan-dev-b96ab1327)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).
