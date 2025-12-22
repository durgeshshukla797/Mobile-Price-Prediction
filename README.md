# 📱 Mobile Price Range Classification Project

A machine learning project that predicts mobile phone price ranges based on specifications using a trained Logistic Regression model.

## 🚀 Quick Start Guide

### Prerequisites
- Python 3.8 or higher
- pip (Python package installer)

### Step 1: Activate Virtual Environment

**Windows (PowerShell):**
```powershell
.\venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
venv\Scripts\activate.bat
```

**Linux/Mac:**
```bash
source venv/bin/activate
```

### Step 2: Install Dependencies (if not already installed)

If packages are missing, install them:
```bash
pip install -r requirements.txt
```

### Step 3: Run the Streamlit App

```bash
streamlit run app.py
```

The app will automatically open in your default web browser at `http://localhost:8501`

## 📋 Project Structure

```
ML_Project/
├── app.py                              # Streamlit web application
├── mobile_price.csv                    # Training dataset
├── mobile_price_predict.sav            # Trained model
├── scaler.pkl                          # Feature scaler
├── power_transformer.pkl               # Power transformer for features
├── requirements.txt                    # Python dependencies
├── Mobile_Price_Range_Classification.ipynb  # Jupyter notebook (training)
├── save_power_transformer.py          # Script to recreate PowerTransformer
└── README.md                           # This file
```

## 🎯 How to Use the App

1. **Open the app** - After running `streamlit run app.py`, the app opens in your browser
2. **Enter phone specifications:**
   - Battery Power (mAh)
   - RAM (MB)
   - Internal Memory (GB)
   - Number of Cores
   - Pixel Height & Width
   - Mobile Weight (g)
   - Screen Height & Width (cm)
3. **Click "Predict Price Range"** button
4. **View the prediction** - The app will show one of:
   - 💰 Low Cost (0)
   - 💸 Medium Cost (1)
   - 💎 High Cost (2)
   - 🚀 Very High Cost (3)

## 🔧 Troubleshooting

### Issue: "ModuleNotFoundError" or missing packages
**Solution:** Install dependencies:
```bash
pip install -r requirements.txt
```

### Issue: "FileNotFoundError" for model files
**Solution:** Ensure these files exist in the project directory:
- `mobile_price_predict.sav`
- `scaler.pkl`
- `power_transformer.pkl`

If `power_transformer.pkl` is missing, run:
```bash
python save_power_transformer.py
```

### Issue: Port already in use
**Solution:** Streamlit will automatically use the next available port, or specify a different port:
```bash
streamlit run app.py --server.port 8502
```

## 📊 Model Information

- **Algorithm:** Logistic Regression (with GridSearchCV hyperparameter tuning)
- **Features:** 7 selected features (screen_area, n_cores, int_memory, mobile_wt, px_area, battery_power, ram)
- **Accuracy:** ~95% on test set
- **Preprocessing:** PowerTransformer + StandardScaler

## 📝 Notes

- The model was trained using the Jupyter notebook `Mobile_Price_Range_Classification.ipynb`
- Feature preprocessing includes PowerTransformer for `screen_area` and `px_area` before scaling
- The app automatically handles feature transformations to match the training pipeline

## 🛠️ Development

To retrain the model:
1. Open `Mobile_Price_Range_Classification.ipynb` in Jupyter
2. Run all cells
3. Ensure `power_transformer.pkl` is saved (add code after Cell 58 if needed)
4. Update model files if retrained

---

**Enjoy predicting mobile phone prices!** 📱✨

