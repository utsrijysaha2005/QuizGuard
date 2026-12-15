# QuizGuard – QR Code, URL & UPI Fraud Risk Detection System

## About the Project

QuizGuard is an AI/ML-based security application designed to help users identify potentially suspicious QR codes, URLs, and UPI payment details.

The system analyzes submitted inputs and provides risk assessments to help users make more informed decisions before opening links or proceeding with digital payments.

## Key Features

- **URL Phishing Detection:** Uses machine learning and deep learning techniques to identify potentially malicious URLs.
- **QR Code Risk Detection:** Extracts and analyzes QR code content to identify suspicious patterns.
- **UPI Fraud Risk Detection:** Uses a separately trained machine learning model to evaluate UPI payment payloads.
- **Risk Assessment:** Presents model predictions and warnings to help users recognize potentially unsafe inputs.
- **Web Interface:** Provides an interface for submitting and evaluating URLs, QR codes, and UPI-related inputs.
- **Browser Extension:** Supports convenient access to security assessments through the browser.

## Technologies Used

- Python
- Machine Learning
- Deep Learning
- Scikit-learn
- TensorFlow / Keras
- Streamlit
- Pandas
- NumPy
- OpenCV
- HTML, CSS and JavaScript

## Project Structure

```text
QuizGuard/
│
├── app.py
├── apin.py
├── trainupi.py
├── upi_features.py
├── payload_router.py
├── requirements.txt
├── .gitignore
├── README.md
│
├── models/
├── data/
├── extension/
├── src/
├── tests/
└── ...
```

*The structure above is illustrative; update it to match the final repository.*

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd QuizGuard
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Application

For the Streamlit interface:

```bash
streamlit run app.py
```

For the API service, if required:

```bash
python apin.py
```

## Model and Dataset Information

QuizGuard uses separate model pipelines for URL, QR code, and UPI risk assessment.

Required trained model artifacts must be available in their expected project directories before running inference.

Some datasets and model artifacts may be distributed separately because of file-size limitations.

Dataset provenance and limitations should be considered when interpreting model performance.

## Important Limitations

- Model predictions are risk assessments, not guarantees that a payment or URL is safe or fraudulent.
- UPI model training data includes synthetic examples; its performance should not be interpreted as verified real-world fraud detection accuracy.
- New phishing and fraud techniques may not be recognized by the current models.
- Users should independently verify payment recipients before completing transactions.

## Academic Project

Developed as a B.Tech Computer Science and Engineering project.

## Disclaimer

QuizGuard is an educational and research-oriented security assistance project. It does not replace official banking security systems or independent verification of payment details.
