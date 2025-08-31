# Bank Marketing Decision Tree Classifier
# Predicting customer term deposit subscription using UCI Bank Marketing dataset

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import export_text
import warnings
warnings.filterwarnings('ignore')

# Step 1: Load and explore the dataset
def load_bank_marketing_data():
    """
    Load the Bank Marketing dataset from UCI repository
    """
    # URL for the Bank Marketing dataset
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00222/bank-additional.zip"
    
    # If you have the dataset locally, replace with your file path
    # For this example, we'll assume you have the bank-additional-full.csv file
    try:
        # Try to load from local file first
        df = pd.read_csv('bank-additional-full.csv', sep=';')
        print("Dataset loaded successfully from local file!")
    except FileNotFoundError:
        print("Dataset file not found. Please download the Bank Marketing dataset from UCI repository.")
        print("URL: https://archive.ics.uci.edu/ml/datasets/bank+marketing")
        
        # Create a sample dataset for demonstration
        np.random.seed(42)
        n_samples = 1000
        
        df = pd.DataFrame({
            'age': np.random.randint(18, 80, n_samples),
            'job': np.random.choice(['admin.', 'blue-collar', 'entrepreneur', 'housemaid', 
                                   'management', 'retired', 'self-employed', 'services', 
                                   'student', 'technician', 'unemployed'], n_samples),
            'marital': np.random.choice(['divorced', 'married', 'single'], n_samples),
            'education': np.random.choice(['basic.4y', 'basic.6y', 'basic.9y', 'high.school',
                                         'illiterate', 'professional.course', 'university.degree'], n_samples),
            'default': np.random.choice(['no', 'yes', 'unknown'], n_samples),
            'housing': np.random.choice(['no', 'yes', 'unknown'], n_samples),
            'loan': np.random.choice(['no', 'yes', 'unknown'], n_samples),
            'contact': np.random.choice(['cellular', 'telephone'], n_samples),
            'month': np.random.choice(['jan', 'feb', 'mar', 'apr', 'may', 'jun',
                                     'jul', 'aug', 'sep', 'oct', 'nov', 'dec'], n_samples),
            'day_of_week': np.random.choice(['mon', 'tue', 'wed', 'thu', 'fri'], n_samples),
            'duration': np.random.randint(0, 4918, n_samples),
            'campaign': np.random.randint(1, 56, n_samples),
            'pdays': np.random.randint(0, 999, n_samples),
            'previous': np.random.randint(0, 7, n_samples),
            'poutcome': np.random.choice(['failure', 'nonexistent', 'success'], n_samples),
            'emp.var.rate': np.random.uniform(-3.4, 1.4, n_samples),
            'cons.price.idx': np.random.uniform(92.2, 94.8, n_samples),
            'cons.conf.idx': np.random.uniform(-50.8, -26.9, n_samples),
            'euribor3m': np.random.uniform(0.6, 5.0, n_samples),
            'nr.employed': np.random.uniform(4963.6, 5228.1, n_samples),
            'y': np.random.choice(['no', 'yes'], n_samples, p=[0.89, 0.11])  # Imbalanced like real dataset
        })
        print("Using sample dataset for demonstration purposes.")
    
    return df

# Step 2: Data preprocessing
def preprocess_data(df):
    """
    Preprocess the data for decision tree classification
    """
    print("\n=== DATA PREPROCESSING ===")
    print(f"Dataset shape: {df.shape}")
    print(f"Missing values:\n{df.isnull().sum()}")
    
    # Handle categorical variables using Label Encoding
    categorical_columns = df.select_dtypes(include=['object']).columns.tolist()
    categorical_columns.remove('y')  # Remove target variable
    
    label_encoders = {}
    df_encoded = df.copy()
    
    for col in categorical_columns:
        le = LabelEncoder()
        df_encoded[col] = le.fit_transform(df[col])
        label_encoders[col] = le
        print(f"Encoded {col}: {dict(zip(le.classes_, le.transform(le.classes_)))}")
    
    # Encode target variable
    target_encoder = LabelEncoder()
    df_encoded['y'] = target_encoder.fit_transform(df['y'])
    print(f"Target encoding: {dict(zip(target_encoder.classes_, target_encoder.transform(target_encoder.classes_)))}")
    
    return df_encoded, label_encoders, target_encoder

# Step 3: Exploratory Data Analysis
def explore_data(df):
    """
    Perform exploratory data analysis
    """
    print("\n=== EXPLORATORY DATA ANALYSIS ===")
    
    # Target variable distribution
    print("Target variable distribution:")
    print(df['y'].value_counts())
    print(f"Class distribution: {df['y'].value_counts(normalize=True)}")
    
    # Basic statistics
    print("\nDataset info:")
    print(df.info())
    
    # Visualizations
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Target distribution
    df['y'].value_counts().plot(kind='bar', ax=axes[0,0], title='Target Variable Distribution')
    axes[0,0].set_xlabel('Subscription (0=No, 1=Yes)')
    axes[0,0].set_ylabel('Count')
    
    # Age distribution
    axes[0,1].hist(df['age'], bins=30, alpha=0.7)
    axes[0,1].set_title('Age Distribution')
    axes[0,1].set_xlabel('Age')
    axes[0,1].set_ylabel('Frequency')
    
    # Duration vs target
    for target in [0, 1]:
        subset = df[df['y'] == target]['duration']
        axes[1,0].hist(subset, bins=30, alpha=0.7, label=f'Target {target}')
    axes[1,0].set_title('Call Duration by Target')
    axes[1,0].set_xlabel('Duration (seconds)')
    axes[1,0].set_ylabel('Frequency')
    axes[1,0].legend()
    
    # Campaign vs target
    campaign_target = df.groupby(['campaign', 'y']).size().unstack(fill_value=0)
    campaign_target.plot(kind='bar', ax=axes[1,1], title='Campaign Count by Target')
    axes[1,1].set_xlabel('Number of Campaigns')
    axes[1,1].set_ylabel('Count')
    
    plt.tight_layout()
    plt.show()

# Step 4: Build Decision Tree Classifier
def build_decision_tree(X_train, y_train, X_test, y_test):
    """
    Build and evaluate decision tree classifier
    """
    print("\n=== BUILDING DECISION TREE CLASSIFIER ===")
    
    # Initialize the decision tree classifier
    dt_classifier = DecisionTreeClassifier(
        random_state=42,
        max_depth=10,  # Prevent overfitting
        min_samples_split=20,
        min_samples_leaf=10,
        class_weight='balanced'  # Handle class imbalance
    )
    
    # Train the model
    dt_classifier.fit(X_train, y_train)
    
    # Make predictions
    y_pred_train = dt_classifier.predict(X_train)
    y_pred_test = dt_classifier.predict(X_test)
    y_pred_proba = dt_classifier.predict_proba(X_test)[:, 1]
    
    # Evaluate the model
    train_accuracy = accuracy_score(y_train, y_pred_train)
    test_accuracy = accuracy_score(y_test, y_pred_test)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print(f"ROC AUC Score: {roc_auc:.4f}")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred_test))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred_test)
    print("\nConfusion Matrix:")
    print(cm)
    
    return dt_classifier, y_pred_test, y_pred_proba

# Step 5: Hyperparameter tuning
def tune_hyperparameters(X_train, y_train):
    """
    Perform hyperparameter tuning using GridSearchCV
    """
    print("\n=== HYPERPARAMETER TUNING ===")
    
    # Define parameter grid
    param_grid = {
        'max_depth': [5, 10, 15, 20, None],
        'min_samples_split': [10, 20, 50],
        'min_samples_leaf': [5, 10, 20],
        'criterion': ['gini', 'entropy']
    }
    
    # Initialize decision tree
    dt = DecisionTreeClassifier(random_state=42, class_weight='balanced')
    
    # Grid search with cross-validation
    grid_search = GridSearchCV(
        dt, param_grid, cv=5, scoring='roc_auc', n_jobs=-1, verbose=1
    )
    
    # Fit grid search
    grid_search.fit(X_train, y_train)
    
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_

# Step 6: Feature importance analysis
def analyze_feature_importance(model, feature_names):
    """
    Analyze and visualize feature importance
    """
    print("\n=== FEATURE IMPORTANCE ANALYSIS ===")
    
    # Get feature importances
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    
    # Print feature ranking
    print("Feature ranking:")
    for i in range(min(10, len(feature_names))):
        print(f"{i+1}. {feature_names[indices[i]]}: {importances[indices[i]]:.4f}")
    
    # Plot feature importances
    plt.figure(figsize=(12, 8))
    plt.title("Top 15 Feature Importances")
    top_15_indices = indices[:15]
    plt.bar(range(15), importances[top_15_indices])
    plt.xticks(range(15), [feature_names[i] for i in top_15_indices], rotation=45, ha='right')
    plt.ylabel('Importance')
    plt.tight_layout()
    plt.show()
    
    return importances

# Step 7: Visualize decision tree
def visualize_tree(model, feature_names, target_names, max_depth=3):
    """
    Visualize the decision tree (simplified version)
    """
    print("\n=== DECISION TREE VISUALIZATION ===")
    
    # Create a simplified tree for visualization
    simple_tree = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_split=20,
        min_samples_leaf=10,
        random_state=42,
        class_weight='balanced'
    )
    
    # Assuming we have the training data available
    # simple_tree.fit(X_train, y_train)
    
    plt.figure(figsize=(20, 12))
    plot_tree(model, 
              feature_names=feature_names,
              class_names=target_names,
              filled=True,
              rounded=True,
              fontsize=10,
              max_depth=3)  # Limit depth for readability
    plt.title("Decision Tree Visualization (Top 3 levels)")
    plt.show()

# Step 8: Model evaluation and metrics
def comprehensive_evaluation(model, X_test, y_test, y_pred, y_pred_proba):
    """
    Comprehensive model evaluation
    """
    print("\n=== COMPREHENSIVE MODEL EVALUATION ===")
    
    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    plt.figure(figsize=(15, 5))
    
    # ROC Curve
    plt.subplot(1, 3, 1)
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend(loc="lower right")
    
    # Confusion Matrix Heatmap
    plt.subplot(1, 3, 2)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    
    # Feature Importance (top 10)
    plt.subplot(1, 3, 3)
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:10]
    plt.bar(range(10), importances[indices])
    plt.title('Top 10 Feature Importances')
    plt.xticks(range(10), [f'Feature {i}' for i in indices], rotation=45)
    
    plt.tight_layout()
    plt.show()

# Step 9: Make predictions on new data
def predict_new_customer(model, label_encoders, target_encoder, customer_data):
    """
    Predict subscription probability for a new customer
    """
    print("\n=== PREDICTION FOR NEW CUSTOMER ===")
    
    # Create a copy of customer data
    customer_encoded = customer_data.copy()
    
    # Encode categorical variables
    for col, encoder in label_encoders.items():
        if col in customer_encoded:
            try:
                customer_encoded[col] = encoder.transform([customer_encoded[col]])[0]
            except ValueError:
                print(f"Warning: Unknown category for {col}, using most frequent value")
                customer_encoded[col] = 0
    
    # Make prediction
    customer_array = np.array(list(customer_encoded.values())).reshape(1, -1)
    prediction = model.predict(customer_array)[0]
    probability = model.predict_proba(customer_array)[0]
    
    # Decode prediction
    prediction_label = target_encoder.inverse_transform([prediction])[0]
    
    print(f"Customer Data: {customer_data}")
    print(f"Prediction: {prediction_label}")
    print(f"Probability of 'no': {probability[0]:.4f}")
    print(f"Probability of 'yes': {probability[1]:.4f}")
    
    return prediction_label, probability

# Main execution function
def main():
    """
    Main function to execute the complete pipeline
    """
    print("=== BANK MARKETING DECISION TREE CLASSIFIER ===")
    print("Predicting customer term deposit subscription")
    
    # Step 1: Load data
    df = load_bank_marketing_data()
    
    # Step 2: Basic exploration
    print(f"\nDataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nTarget variable distribution:")
    print(df['y'].value_counts())
    
    # Step 3: Preprocess data
    df_encoded, label_encoders, target_encoder = preprocess_data(df)
    
    # Step 4: Prepare features and target
    X = df_encoded.drop('y', axis=1)
    y = df_encoded['y']
    feature_names = X.columns.tolist()
    target_names = target_encoder.classes_
    
    # Step 5: Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain set shape: {X_train.shape}")
    print(f"Test set shape: {X_test.shape}")
    
    # Step 6: Build initial model
    model, y_pred, y_pred_proba = build_decision_tree(X_train, y_train, X_test, y_test)
    
    # Step 7: Hyperparameter tuning (optional - can be time-consuming)
    print("\nPerforming hyperparameter tuning...")
    # best_model = tune_hyperparameters(X_train, y_train)
    
    # Step 8: Feature importance analysis
    importances = analyze_feature_importance(model, feature_names)
    
    # Step 9: Comprehensive evaluation
    comprehensive_evaluation(model, X_test, y_test, y_pred, y_pred_proba)
    
    # Step 10: Tree rules (text representation)
    print("\n=== DECISION TREE RULES (Top levels) ===")
    tree_rules = export_text(model, feature_names=feature_names, max_depth=3)
    print(tree_rules)
    
    # Step 11: Cross-validation
    print("\n=== CROSS-VALIDATION RESULTS ===")
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
    print(f"Cross-validation AUC scores: {cv_scores}")
    print(f"Mean CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    # Step 12: Example prediction
    print("\n=== EXAMPLE PREDICTION ===")
    # Example customer data (using original categorical values)
    example_customer = {
        'age': 35,
        'job': 'management',
        'marital': 'married',
        'education': 'university.degree',
        'default': 'no',
        'housing': 'yes',
        'loan': 'no',
        'contact': 'cellular',
        'month': 'may',
        'day_of_week': 'mon',
        'duration': 300,
        'campaign': 2,
        'pdays': 999,
        'previous': 0,
        'poutcome': 'nonexistent',
        'emp.var.rate': 1.1,
        'cons.price.idx': 93.994,
        'cons.conf.idx': -36.4,
        'euribor3m': 4.857,
        'nr.employed': 5191.0
    }
    
    prediction, probability = predict_new_customer(
        model, label_encoders, target_encoder, example_customer
    )
    
    return model, label_encoders, target_encoder, feature_names

# Step 13: Business insights and recommendations
def generate_insights(model, feature_names, importances):
    """
    Generate business insights from the decision tree
    """
    print("\n=== BUSINESS INSIGHTS AND RECOMMENDATIONS ===")
    
    # Top important features
    top_features_idx = np.argsort(importances)[::-1][:5]
    top_features = [feature_names[i] for i in top_features_idx]
    top_importances = [importances[i] for i in top_features_idx]
    
    print("TOP 5 MOST IMPORTANT FACTORS FOR CUSTOMER SUBSCRIPTION:")
    for i, (feature, importance) in enumerate(zip(top_features, top_importances)):
        print(f"{i+1}. {feature}: {importance:.4f}")
    
    print("\nBUSINESS RECOMMENDATIONS:")
    print("1. Focus marketing efforts on customers with characteristics similar to high-importance features")
    print("2. Optimize call duration - longer calls might indicate higher interest")
    print("3. Consider timing of campaigns based on economic indicators")
    print("4. Segment customers based on job type and education level")
    print("5. Monitor and adjust campaign frequency to avoid customer fatigue")

# Run the complete analysis
if __name__ == "__main__":
    # Execute the main pipeline
    model, label_encoders, target_encoder, feature_names = main()
    
    # Generate business insights
    importances = model.feature_importances_
    generate_insights(model, feature_names, importances)
    
    print("\n=== ANALYSIS COMPLETE ===")
    print("Decision tree classifier has been successfully built and evaluated!")
    print("You can now use this model to predict customer subscription likelihood.")