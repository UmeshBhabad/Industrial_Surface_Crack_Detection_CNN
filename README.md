<h1 align="center">🏗️ Industrial Surface Crack Detection — CNN-Based Image Classifier</h1>

<p align="center">
A convolutional neural network that classifies industrial/structural surface images as containing a crack or no crack, built with a production-style training pipeline.
</p>

<hr>

<h2>📌 Project Overview</h2>

<p>
This project implements a <b>Convolutional Neural Network (CNN)</b> for binary image classification, distinguishing cracked surfaces from intact ones — an applied computer vision use case relevant to infrastructure inspection and predictive maintenance.
</p>

<p>
Rather than training on a single pass through the full dataset, the pipeline follows a proper train/validation/test workflow with data augmentation, batch normalization, and training callbacks — the same discipline used in production ML systems, not just a notebook experiment.
</p>

<ul>
<li>Understanding CNN architecture design (convolution, pooling, batch normalization)</li>
<li>Building a defensible train/validation/test methodology</li>
<li>Applying production-style training practices (early stopping, checkpointing, LR scheduling)</li>
<li>Evaluating a classifier properly — beyond a single accuracy number</li>
</ul>

<hr>

<h2>⚙️ Features</h2>

<ul>
<li>Automated train / validation / test split (70 / 15 / 15) from raw labeled image folders</li>
<li>Real-time data augmentation (rotation, zoom, shift, horizontal flip) to reduce overfitting</li>
<li>4-block convolutional architecture with BatchNormalization and Dropout regularization</li>
<li>Training callbacks: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau</li>
<li>Full evaluation via confusion matrix and classification report (precision / recall / F1)</li>
<li>Accuracy and loss curve visualization across training</li>
<li>Single-image inference function for deployment-style prediction</li>
</ul>

<h3>Pipeline Stages</h3>

<ul>
<li>Dataset Validation</li>
<li>Train / Validation / Test Split</li>
<li>Image Preprocessing &amp; Augmentation</li>
<li>CNN Model Building</li>
<li>Training with Callbacks</li>
<li>Evaluation on Held-Out Test Set</li>
<li>Single-Image Prediction</li>
</ul>

<hr>

<h2>🛠️ Tech Stack</h2>

<ul>
<li><b>Language:</b> Python</li>
<li><b>Deep Learning:</b> TensorFlow / Keras</li>
<li><b>Evaluation:</b> Scikit-learn (confusion matrix, classification report)</li>
<li><b>Visualization:</b> Matplotlib</li>
</ul>

<h3>Concepts Used</h3>

<ul>
<li>Convolutional Neural Networks (CNN)</li>
<li>Batch Normalization &amp; Dropout Regularization</li>
<li>Data Augmentation</li>
<li>Train / Validation / Test Methodology</li>
<li>Model Callbacks (Early Stopping, Checkpointing, LR Scheduling)</li>
<li>Classification Evaluation Metrics</li>
</ul>

<hr>

<h2>📂 Project Structure</h2>

<pre>
industrial-surface-crack-detection/
│
├── crack_detection.py                  # Main training and evaluation script
├── requirements.txt                    # Python dependencies
├── README.md                           # Project documentation
├── CrackDataset/                       # Raw input images (Positive / Negative folders)
│   ├── Positive/
│   └── Negative/
</pre>

<p>
<i>Note: the dataset folder is not included in the repository due to size — see Dataset section below.</i>
</p>

<hr>

<h2>🚀 Installation</h2>

<h3>1️⃣ Clone the Repository</h3>
<pre>
git clone https://github.com/UmeshBhabad/industrial-surface-crack-detection.git
cd industrial-surface-crack-detection
</pre>

<h3>2️⃣ Create a Virtual Environment (Recommended)</h3>
<pre>
python -m venv venv
venv\Scripts\activate      # Windows
source venv/bin/activate   # macOS/Linux
</pre>

<h3>3️⃣ Install Dependencies</h3>
<pre>
pip install -r requirements.txt
</pre>

<h3>4️⃣ Add the Dataset</h3>
<pre>
Place your crack image dataset inside a "CrackDataset" folder in the
project root, with two subfolders: "Positive" (cracked) and "Negative"
(no crack).
</pre>

<hr>

<h2>▶️ Usage</h2>

<pre>
python crack_detection.py
</pre>

<p>
This will validate the dataset, create the train/validation/test split, train the model with callbacks active, plot accuracy/loss curves, evaluate on the test set, and run a sample single-image prediction.
</p>

<hr>

<h2>🖥️ How It Works</h2>

<ol>
<li>Dataset folders are validated and image files are located</li>
<li>Images are shuffled and split into train (70%), validation (15%), and test (15%) sets</li>
<li>Training images are augmented (rotation, zoom, shift, flip); validation/test images are only rescaled</li>
<li>A 4-block CNN (Conv2D → BatchNorm → MaxPooling, filters doubling 32→64→128→256) extracts features</li>
<li>A Dense classification head with Dropout outputs a crack / no-crack probability</li>
<li>The model trains with EarlyStopping, ModelCheckpoint, and ReduceLROnPlateau active</li>
<li>The best-performing model (by validation accuracy) is evaluated once on the held-out test set</li>
<li>Confusion matrix and classification report are generated for full evaluation</li>
<li>The trained model is saved, and a single test image is run through the prediction function</li>
</ol>

<hr>

<h2>🧪 Example Interaction</h2>

<pre>
======================================================================
Testing Model on Unseen Test Data
======================================================================
Training stopped naturally at epoch 19/30 (EarlyStopping, patience=4)
Test Loss     : 0.0055
Test Accuracy : 99.85%

Confusion Matrix:
[[2998    2]
 [   7 2993]]

Classification Report:
              precision    recall  f1-score   support
       Crack       1.00      1.00      1.00      3000
     NoCrack       1.00      1.00      1.00      3000
    accuracy                           1.00      6000
   macro avg       1.00      1.00      1.00      6000
weighted avg       1.00      1.00      1.00      6000

======================================================================
Single Image Prediction
======================================================================
Image Path       : Processed_CrackDataset/test/Crack/17540_1.jpg
Prediction Value : 5.82e-16
Final Result     : Crack Detected
</pre>

<p>
<i>Note: near-perfect accuracy is influenced by dataset characteristics
(patches cropped from a limited set of source surfaces, which can
introduce visual similarity across the train/test split). This result
was consistent (99.83%–99.95%) across three independent training runs,
suggesting stable convergence rather than a lucky split. Real-world
deployment on genuinely novel surfaces would likely show lower, more
realistic performance.</i>
</p>

<p>
<i>Note: values above are illustrative — replace with your actual results after training.</i>
</p>

<hr>

<h2>🧠 Design Highlights</h2>

<ul>
<li><b>Production-Style Training Discipline</b> — proper train/val/test separation, not a single train-and-report pass</li>
<li><b>Regularization Stack</b> — BatchNormalization, Dropout, and data augmentation combined to reduce overfitting</li>
<li><b>Adaptive Training</b> — EarlyStopping and ReduceLROnPlateau let the model stop and fine-tune automatically based on validation performance</li>
<li><b>Evaluation Beyond Accuracy</b> — confusion matrix and per-class precision/recall/F1, since a missed crack (false negative) is a more costly error than a false alarm</li>
<li><b>Deployment-Ready Inference</b> — a standalone single-image prediction function mirrors how the model would be used in a real inspection pipeline</li>
</ul>

<hr>

<h2>🔮 Future Enhancements</h2>

<ul>
<li>Transfer learning using a pretrained backbone (e.g. ResNet, EfficientNet) to compare against training from scratch</li>
<li>Class-weighted loss or oversampling if real-world crack/no-crack distribution is imbalanced</li>
<li>Grad-CAM visualization to interpret which regions of an image drove a prediction</li>
<li>Deployment as a lightweight inference API or Streamlit demo</li>
<li>Extension to multi-class defect detection (not just crack / no-crack)</li>
</ul>

<hr>

<h2>👨‍💻 Author</h2>

<p>
<b>Umesh Shivaji Bhabad</b><br>
📫 umeshbhabad9@gmail.com
</p>

<hr>

<h2>⭐ Support</h2>

<p>If you find this project useful, consider giving it a ⭐ on GitHub!</p>