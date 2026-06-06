"""
Titanic Survival Predictor
A complete machine learning solution for the classic Titanic classification problem
Author: Data Science Enthusiast
"""

# ============================================================================
# 1. IMPORT LIBRARIES
# ============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Machine Learning Libraries
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, roc_curve, 
                             confusion_matrix, classification_report)
from sklearn.impute import SimpleImputer

# Set style for better visualizations
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================================================
# 2. DATA LOADING AND INITIAL EXPLORATION
# ============================================================================

class TitanicDataLoader:
    """Handle data loading and initial inspection"""
    
    def __init__(self, train_path, test_path=None):
        self.train_path = train_path
        self.test_path = test_path
        self.train_data = None
        self.test_data = None
        
    def load_data(self):
        """Load training and test datasets"""
        print("="*60)
        print("LOADING TITANIC DATASET")
        print("="*60)
        
        # Load training data
        self.train_data = pd.read_csv(self.train_path)
        print(f"\n✅ Training data loaded: {self.train_data.shape[0]} rows, {self.train_data.shape[1]} columns")
        
        # Load test data if provided
        if self.test_path:
            self.test_data = pd.read_csv(self.test_path)
            print(f"✅ Test data loaded: {self.test_data.shape[0]} rows, {self.test_data.shape[1]} columns")
        
        return self.train_data, self.test_data
    
    def initial_inspection(self):
        """Perform initial data inspection"""
        print("\n" + "="*60)
        print("INITIAL DATA INSPECTION")
        print("="*60)
        
        print("\n📊 First 5 rows of training data:")
        print(self.train_data.head())
        
        print("\n📊 Dataset Info:")
        print(self.train_data.info())
        
        print("\n📊 Basic Statistics:")
        print(self.train_data.describe())
        
        print("\n📊 Missing Values:")
        missing_data = self.train_data.isnull().sum()
        missing_percent = (missing_data / len(self.train_data)) * 100
        missing_df = pd.DataFrame({
            'Missing Count': missing_data,
            'Percentage': missing_percent
        })
        print(missing_df[missing_df['Missing Count'] > 0])

# ============================================================================
# 3. EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================

class TitanicEDA:
    """Perform exploratory data analysis and visualization"""
    
    def __init__(self, data):
        self.data = data
        
    def plot_survival_distribution(self):
        """Plot overall survival distribution"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Count plot
        survival_counts = self.data['Survived'].value_counts()
        axes[0].bar(['Did Not Survive', 'Survived'], survival_counts.values, 
                   color=['#ff6b6b', '#51cf66'])
        axes[0].set_title('Survival Distribution', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Count')
        
        # Pie chart
        colors = ['#ff6b6b', '#51cf66']
        axes[1].pie(survival_counts.values, labels=['Did Not Survive', 'Survived'], 
                   autopct='%1.1f%%', colors=colors, startangle=90)
        axes[1].set_title('Survival Percentage', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.show()
        
    def plot_survival_by_gender(self):
        """Plot survival distribution by gender"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Count plot
        sns.countplot(data=self.data, x='Sex', hue='Survived', ax=axes[0])
        axes[0].set_title('Survival Count by Gender', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Gender')
        axes[0].legend(['Did Not Survive', 'Survived'])
        
        # Percentage plot
        gender_survival = self.data.groupby('Sex')['Survived'].mean() * 100
        axes[1].bar(['Female', 'Male'], gender_survival.values, 
                   color=['#ffa94d', '#4dabf7'])
        axes[1].set_title('Survival Rate by Gender (%)', fontsize=14, fontweight='bold')
        axes[1].set_ylabel('Survival Rate (%)')
        
        # Add percentage labels
        for i, v in enumerate(gender_survival.values):
            axes[1].text(i, v + 1, f'{v:.1f}%', ha='center', fontweight='bold')
        
        plt.tight_layout()
        plt.show()
        
    def plot_survival_by_class(self):
        """Plot survival distribution by passenger class"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Count plot
        sns.countplot(data=self.data, x='Pclass', hue='Survived', ax=axes[0])
        axes[0].set_title('Survival Count by Passenger Class', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Passenger Class')
        axes[0].legend(['Did Not Survive', 'Survived'])
        
        # Percentage plot
        class_survival = self.data.groupby('Pclass')['Survived'].mean() * 100
        axes[1].bar(['1st Class', '2nd Class', '3rd Class'], class_survival.values,
                   color=['#ffd43b', '#ff922b', '#ff6b6b'])
        axes[1].set_title('Survival Rate by Class (%)', fontsize=14, fontweight='bold')
        axes[1].set_ylabel('Survival Rate (%)')
        
        # Add percentage labels
        for i, v in enumerate(class_survival.values):
            axes[1].text(i, v + 1, f'{v:.1f}%', ha='center', fontweight='bold')
        
        plt.tight_layout()
        plt.show()
        
    def plot_age_distribution(self):
        """Plot age distribution by survival"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Age distribution histogram
        axes[0].hist([self.data[self.data['Survived']==0]['Age'].dropna(),
                     self.data[self.data['Survived']==1]['Age'].dropna()],
                    bins=20, label=['Did Not Survive', 'Survived'], 
                    color=['#ff6b6b', '#51cf66'], alpha=0.7)
        axes[0].set_title('Age Distribution by Survival', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Age')
        axes[0].set_ylabel('Count')
        axes[0].legend()
        
        # Box plot
        sns.boxplot(data=self.data, x='Survived', y='Age', ax=axes[1])
        axes[1].set_title('Age Box Plot by Survival', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Survived')
        axes[1].set_xticklabels(['Did Not Survive', 'Survived'])
        
        plt.tight_layout()
        plt.show()
        
    def plot_correlation_heatmap(self):
        """Plot correlation heatmap of numerical features"""
        # Select numerical columns
        numerical_cols = self.data.select_dtypes(include=[np.number]).columns
        corr_matrix = self.data[numerical_cols].corr()
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, linewidths=1, cbar_kws={"shrink": 0.8})
        plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()

# ============================================================================
# 4. DATA PREPROCESSING AND FEATURE ENGINEERING
# ============================================================================

class TitanicPreprocessor:
    """Handle all data preprocessing and feature engineering"""
    
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='median')
        
    def extract_title(self, name):
        """Extract title from name"""
        title = name.split(',')[1].split('.')[0].strip()
        return title
        
    def simplify_title(self, title):
        """Simplify and group titles"""
        title_mapping = {
            'Mr': 'Mr',
            'Mrs': 'Mrs',
            'Miss': 'Miss',
            'Master': 'Master',
            'Dr': 'Rare',
            'Rev': 'Rare',
            'Col': 'Rare',
            'Major': 'Rare',
            'Mlle': 'Miss',
            'Countess': 'Rare',
            'Ms': 'Miss',
            'Lady': 'Rare',
            'Jonkheer': 'Rare',
            'Don': 'Rare',
            'Dona': 'Rare',
            'Mme': 'Mrs',
            'Capt': 'Rare',
            'Sir': 'Rare'
        }
        return title_mapping.get(title, 'Rare')
    
    def create_features(self, df):
        """Create new features"""
        data = df.copy()
        
        # Create Title feature from Name
        data['Title'] = data['Name'].apply(self.extract_title)
        data['Title'] = data['Title'].apply(self.simplify_title)
        
        # Create Family Size feature
        data['FamilySize'] = data['SibSp'] + data['Parch'] + 1
        
        # Create IsAlone feature
        data['IsAlone'] = (data['FamilySize'] == 1).astype(int)
        
        # Create Age bands (for visualization, not always used in model)
        data['AgeBand'] = pd.cut(data['Age'], bins=[0, 12, 18, 35, 60, 100], 
                                 labels=['Child', 'Teenager', 'Adult', 'Middle-aged', 'Senior'])
        
        # Create Fare bands
        data['FareBand'] = pd.qcut(data['Fare'].fillna(data['Fare'].median()), 
                                   4, labels=['Low', 'Medium', 'High', 'Very High'])
        
        return data
    
    def handle_missing_values(self, df):
        """Handle missing values in the dataset"""
        data = df.copy()
        
        # Fill missing Age with median based on Title and Pclass
        data['Age'] = data.groupby(['Title', 'Pclass'])['Age'].transform(
            lambda x: x.fillna(x.median())
        )
        
        # Fill any remaining missing Age with overall median
        data['Age'].fillna(data['Age'].median(), inplace=True)
        
        # Fill missing Embarked with mode
        data['Embarked'].fillna(data['Embarked'].mode()[0], inplace=True)
        
        # Fill missing Fare with median
        data['Fare'].fillna(data['Fare'].median(), inplace=True)
        
        # Drop Cabin (too many missing values)
        data.drop('Cabin', axis=1, inplace=True)
        
        return data
    
    def encode_categorical(self, df, fit_encoders=True):
        """Encode categorical variables"""
        data = df.copy()
        
        # Encode Sex
        if fit_encoders:
            self.label_encoders['Sex'] = LabelEncoder()
            data['Sex'] = self.label_encoders['Sex'].fit_transform(data['Sex'])
        else:
            data['Sex'] = self.label_encoders['Sex'].transform(data['Sex'])
        
        # One-hot encode other categorical features
        categorical_cols = ['Embarked', 'Title']
        data = pd.get_dummies(data, columns=categorical_cols, prefix=categorical_cols)
        
        return data
    
    def select_features(self, df, is_training=True):
        """Select and prepare final features"""
        data = df.copy()
        
        # Define features to use
        base_features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'FamilySize', 'IsAlone']
        
        # Add one-hot encoded columns
        onehot_cols = [col for col in data.columns if col.startswith(('Embarked_', 'Title_'))]
        features = base_features + onehot_cols
        
        # Handle missing columns during test phase
        if not is_training:
            for col in features:
                if col not in data.columns:
                    data[col] = 0
        
        return data[features]
    
    def scale_features(self, X_train, X_test=None):
        """Scale numerical features"""
        # Select numerical columns to scale
        numerical_cols = ['Age', 'Fare', 'FamilySize']
        
        # Fit on training data
        X_train_scaled = X_train.copy()
        X_train_scaled[numerical_cols] = self.scaler.fit_transform(X_train[numerical_cols])
        
        if X_test is not None:
            X_test_scaled = X_test.copy()
            X_test_scaled[numerical_cols] = self.scaler.transform(X_test[numerical_cols])
            return X_train_scaled, X_test_scaled
        
        return X_train_scaled
    
    def preprocess(self, train_data, test_data=None, fit_preprocessor=True):
        """Complete preprocessing pipeline"""
        print("\n" + "="*60)
        print("DATA PREPROCESSING AND FEATURE ENGINEERING")
        print("="*60)
        
        # Create features
        print("\n🔧 Creating new features...")
        train_processed = self.create_features(train_data)
        if test_data is not None:
            test_processed = self.create_features(test_data)
        
        # Handle missing values
        print("🔧 Handling missing values...")
        train_processed = self.handle_missing_values(train_processed)
        if test_data is not None:
            test_processed = self.handle_missing_values(test_processed)
        
        # Encode categorical variables
        print("🔧 Encoding categorical variables...")
        train_encoded = self.encode_categorical(train_processed, fit_encoders=fit_preprocessor)
        if test_data is not None:
            test_encoded = self.encode_categorical(test_processed, fit_encoders=False)
        
        # Select features
        print("🔧 Selecting final features...")
        X_train = self.select_features(train_encoded, is_training=True)
        y_train = train_processed['Survived'] if 'Survived' in train_processed.columns else None
        
        if test_data is not None:
            X_test = self.select_features(test_encoded, is_training=False)
            passenger_ids = test_data['PassengerId'] if 'PassengerId' in test_data.columns else None
        else:
            X_test, passenger_ids = None, None
        
        # Scale features
        print("🔧 Scaling numerical features...")
        if X_test is not None:
            X_train_scaled, X_test_scaled = self.scale_features(X_train, X_test)
        else:
            X_train_scaled = self.scale_features(X_train)
            X_test_scaled = None
        
        print("\n✅ Preprocessing completed!")
        print(f"   Final training features shape: {X_train_scaled.shape}")
        if X_test_scaled is not None:
            print(f"   Final test features shape: {X_test_scaled.shape}")
        
        return X_train_scaled, y_train, X_test_scaled, passenger_ids

# ============================================================================
# 5. MODEL TRAINING AND EVALUATION
# ============================================================================

class TitanicModel:
    """Build, train, and evaluate the Logistic Regression model"""
    
    def __init__(self):
        self.model = None
        self.best_params = None
        
    def train_with_cv(self, X_train, y_train):
        """Train model with cross-validation and hyperparameter tuning"""
        print("\n" + "="*60)
        print("MODEL TRAINING WITH HYPERPARAMETER TUNING")
        print("="*60)
        
        # Define parameter grid for Logistic Regression
        param_grid = {
            'C': [0.001, 0.01, 0.1, 1, 10, 100],
            'penalty': ['l1', 'l2'],
            'solver': ['liblinear', 'saga']
        }
        
        # Create Logistic Regression model
        lr = LogisticRegression(random_state=42, max_iter=1000)
        
        # Perform Grid Search with Cross-Validation
        print("\n🔍 Performing Grid Search with Cross-Validation...")
        grid_search = GridSearchCV(
            estimator=lr,
            param_grid=param_grid,
            cv=5,
            scoring='accuracy',
            n_jobs=-1,
            verbose=1
        )
        
        grid_search.fit(X_train, y_train)
        
        # Get best parameters
        self.best_params = grid_search.best_params_
        self.model = grid_search.best_estimator_
        
        print(f"\n✅ Best Parameters: {self.best_params}")
        print(f"✅ Best Cross-Validation Accuracy: {grid_search.best_score_:.4f}")
        
        return self.model
    
    def evaluate_model(self, X_val, y_val):
        """Comprehensive model evaluation"""
        print("\n" + "="*60)
        print("MODEL EVALUATION")
        print("="*60)
        
        # Make predictions
        y_pred = self.model.predict(X_val)
        y_pred_proba = self.model.predict_proba(X_val)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_val, y_pred)
        precision = precision_score(y_val, y_pred)
        recall = recall_score(y_val, y_pred)
        f1 = f1_score(y_val, y_pred)
        roc_auc = roc_auc_score(y_val, y_pred_proba)
        
        # Print metrics
        print("\n📊 Performance Metrics:")
        print(f"   Accuracy:  {accuracy:.4f}")
        print(f"   Precision: {precision:.4f}")
        print(f"   Recall:    {recall:.4f}")
        print(f"   F1-Score:  {f1:.4f}")
        print(f"   ROC-AUC:   {roc_auc:.4f}")
        
        # Classification Report
        print("\n📊 Classification Report:")
        print(classification_report(y_val, y_pred, 
                                   target_names=['Did Not Survive', 'Survived']))
        
        # Confusion Matrix
        cm = confusion_matrix(y_val, y_pred)
        self.plot_confusion_matrix(cm)
        
        # ROC Curve
        self.plot_roc_curve(y_val, y_pred_proba)
        
        # Feature Importance (Coefficients)
        self.plot_feature_importance(X_val.columns)
        
        return {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'roc_auc': roc_auc,
            'predictions': y_pred,
            'probabilities': y_pred_proba
        }
    
    def plot_confusion_matrix(self, cm):
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Did Not Survive', 'Survived'],
                   yticklabels=['Did Not Survive', 'Survived'])
        plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
        plt.ylabel('Actual')
        plt.xlabel('Predicted')
        plt.show()
    
    def plot_roc_curve(self, y_val, y_pred_proba):
        """Plot ROC curve"""
        fpr, tpr, thresholds = roc_curve(y_val, y_pred_proba)
        roc_auc = roc_auc_score(y_val, y_pred_proba)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Random')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Receiver Operating Characteristic (ROC) Curve', 
                 fontsize=14, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        plt.show()
    
    def plot_feature_importance(self, feature_names):
        """Plot feature importance (coefficients)"""
        coefficients = self.model.coef_[0]
        
        # Create dataframe for plotting
        feature_importance = pd.DataFrame({
            'Feature': feature_names,
            'Coefficient': coefficients
        }).sort_values('Coefficient', ascending=True)
        
        plt.figure(figsize=(10, 8))
        colors = ['#ff6b6b' if x < 0 else '#51cf66' for x in feature_importance['Coefficient']]
        plt.barh(feature_importance['Feature'], feature_importance['Coefficient'], color=colors)
        plt.xlabel('Coefficient Value')
        plt.title('Feature Importance (Logistic Regression Coefficients)', 
                 fontsize=14, fontweight='bold')
        plt.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.show()
        
        print("\n🔍 Top 5 Positive Factors for Survival:")
        print(feature_importance.tail(5).to_string(index=False))
        print("\n🔍 Top 5 Negative Factors for Survival:")
        print(feature_importance.head(5).to_string(index=False))

# ============================================================================
# 6. PREDICTIONS AND SUBMISSION
# ============================================================================

class TitanicPredictor:
    """Make predictions and prepare submission file"""
    
    def __init__(self, model):
        self.model = model
        
    def predict(self, X_test, passenger_ids):
        """Make predictions on test data"""
        print("\n" + "="*60)
        print("MAKING PREDICTIONS ON TEST DATA")
        print("="*60)
        
        # Make predictions
        predictions = self.model.predict(X_test)
        probabilities = self.model.predict_proba(X_test)[:, 1]
        
        # Create submission dataframe
        submission = pd.DataFrame({
            'PassengerId': passenger_ids,
            'Survived': predictions,
            'Survival_Probability': probabilities
        })
        
        print(f"\n✅ Predictions made for {len(submission)} passengers")
        print("\n📊 First 10 predictions:")
        print(submission.head(10))
        
        return submission
    
    def save_submission(self, submission, filename='titanic_submission.csv'):
        """Save submission to CSV"""
        submission[['PassengerId', 'Survived']].to_csv(filename, index=False)
        print(f"\n✅ Submission saved to '{filename}'")
        
    def analyze_predictions(self, submission, original_test):
        """Analyze prediction distribution"""
        plt.figure(figsize=(12, 4))
        
        plt.subplot(1, 3, 1)
        survival_counts = submission['Survived'].value_counts()
        plt.pie(survival_counts.values, labels=['Did Not Survive', 'Survived'],
               autopct='%1.1f%%', colors=['#ff6b6b', '#51cf66'])
        plt.title('Predicted Survival Distribution', fontweight='bold')
        
        plt.subplot(1, 3, 2)
        plt.hist(submission['Survival_Probability'], bins=20, 
                color='#4dabf7', edgecolor='black', alpha=0.7)
        plt.xlabel('Survival Probability')
        plt.ylabel('Count')
        plt.title('Probability Distribution', fontweight='bold')
        
        plt.subplot(1, 3, 3)
        if 'Sex' in original_test.columns:
            test_with_pred = pd.concat([original_test.reset_index(drop=True), 
                                       submission], axis=1)
            gender_survival = test_with_pred.groupby('Sex')['Survived'].mean()
            plt.bar(['Female', 'Male'], gender_survival.values, 
                   color=['#ffa94d', '#4dabf7'])
            plt.ylabel('Survival Rate')
            plt.title('Predicted Survival by Gender', fontweight='bold')
            for i, v in enumerate(gender_survival.values):
                plt.text(i, v + 0.01, f'{v:.2f}', ha='center', fontweight='bold')
        
        plt.tight_layout()
        plt.show()

# ============================================================================
# 7. MAIN EXECUTION PIPELINE
# ============================================================================

def main():
    """Main execution function"""
    
    # Initialize components
    data_loader = TitanicDataLoader('train.csv', 'test.csv')
    preprocessor = TitanicPreprocessor()
    
    # Load data
    train_data, test_data = data_loader.load_data()
    
    # Perform EDA
    print("\n" + "="*60)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*60)
    eda = TitanicEDA(train_data)
    eda.plot_survival_distribution()
    eda.plot_survival_by_gender()
    eda.plot_survival_by_class()
    eda.plot_age_distribution()
    eda.plot_correlation_heatmap()
    
    # Preprocess data
    X_train, y_train, X_test, passenger_ids = preprocessor.preprocess(train_data, test_data)
    
    # Split training data for validation
    X_train_final, X_val, y_train_final, y_val = train_test_split(
        X_train, y_train, test_size=0.2, random_state=42, stratify=y_train
    )
    
    print(f"\n📊 Data Split:")
    print(f"   Training set: {X_train_final.shape[0]} samples")
    print(f"   Validation set: {X_val.shape[0]} samples")
    
    # Train model
    model_builder = TitanicModel()
    model = model_builder.train_with_cv(X_train_final, y_train_final)
    
    # Evaluate model
    evaluation_results = model_builder.evaluate_model(X_val, y_val)
    
    # Make predictions on test data
    if X_test is not None and passenger_ids is not None:
        predictor = TitanicPredictor(model)
        submission = predictor.predict(X_test, passenger_ids)
        predictor.save_submission(submission)
        predictor.analyze_predictions(submission, test_data)
    
    print("\n" + "="*60)
    print("PROJECT COMPLETED SUCCESSFULLY! 🎉")
    print("="*60)
    
    return model, evaluation_results

# ============================================================================
# 8. ADDITIONAL ANALYSIS FUNCTIONS
# ============================================================================

def analyze_misclassifications(model, X_val, y_val, feature_names):
    """Analyze cases where model made wrong predictions"""
    y_pred = model.predict(X_val)
    misclassified = X_val[y_val != y_pred]
    actual = y_val[y_val != y_pred]
    predicted = y_pred[y_val != y_pred]
    
    print("\n" + "="*60)
    print("MISCLASSIFICATION ANALYSIS")
    print("="*60)
    
    print(f"\n📊 Total misclassifications: {len(misclassified)}")
    
    # Analyze misclassification patterns
    false_negatives = (actual == 1) & (predicted == 0)
    false_positives = (actual == 0) & (predicted == 1)
    
    print(f"\n   False Negatives (Predicted dead, actually survived): {false_negatives.sum()}")
    print(f"   False Positives (Predicted survived, actually dead): {false_positives.sum()}")
    
    return misclassified

def compare_models(X_train, y_train, X_val, y_val):
    """Compare Logistic Regression with other models"""
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.svm import SVC
    
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Random Forest': RandomForestClassifier(random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42),
        'SVM': SVC(random_state=42, probability=True)
    }
    
    results = {}
    
    print("\n" + "="*60)
    print("MODEL COMPARISON")
    print("="*60)
    
    for name, model in models.items():
        # Train model
        model.fit(X_train, y_train)
        
        # Make predictions
        y_pred = model.predict(X_val)
        y_pred_proba = model.predict_proba(X_val)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_val, y_pred)
        roc_auc = roc_auc_score(y_val, y_pred_proba)
        
        results[name] = {
            'accuracy': accuracy,
            'roc_auc': roc_auc,
            'model': model
        }
        
        print(f"\n{name}:")
        print(f"   Accuracy: {accuracy:.4f}")
        print(f"   ROC-AUC: {roc_auc:.4f}")
    
    # Plot comparison
    plt.figure(figsize=(10, 6))
    x = range(len(results))
    accuracies = [results[m]['accuracy'] for m in results]
    roc_aucs = [results[m]['roc_auc'] for m in results]
    
    plt.bar([i - 0.2 for i in x], accuracies, width=0.4, label='Accuracy', color='#4dabf7')
    plt.bar([i + 0.2 for i in x], roc_aucs, width=0.4, label='ROC-AUC', color='#51cf66')
    
    plt.xlabel('Models')
    plt.ylabel('Score')
    plt.title('Model Performance Comparison', fontweight='bold')
    plt.xticks(x, results.keys(), rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.show()
    
    return results

# ============================================================================
# 9. RUN THE PROJECT
# ============================================================================

if __name__ == "__main__":
    # Run the main pipeline
    best_model, evaluation = main()
    
    # Optional: Run additional analysis
    # misclassified = analyze_misclassifications(best_model, X_val, y_val, X_train.columns)
    # model_comparison = compare_models(X_train_final, y_train_final, X_val, y_val)