import mlflow
import mlflow.sklearn
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
import dagshub

dagshub.init(repo_owner='pratikgupta208002', repo_name='mlflow-dagshub-demo', mlflow=True)

#Load the iris dataset
mlflow.set_tracking_uri("https://dagshub.com/pratikgupta208002/mlflow-dagshub-demo.mlflow")
iris = load_iris()
X = iris.data
y = iris.target

#Split the dataset into training and testing sets
X_train, X_test, y_train, y_test  = train_test_split(X, y, test_size=0.2, random_state=42)

#Define the parameters for the Random Forest model
max_depth=15


mlflow.set_experiment("iris-dt")
# apply mlflow
with mlflow.start_run():
    dt = DecisionTreeClassifier(max_depth=max_depth )
    dt.fit(X_train,y_train)
    y_pred = dt.predict(X_test)
    accuracy = accuracy_score(y_test,y_pred)

    mlflow.log_metric('accuracy',accuracy)
    mlflow.log_param('max_depth',max_depth)
    
    
#   Create a confusion arts plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6,6))
    sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=iris.target_names,yticklabels=iris.target_names)
    plt.xlabel("Actual")
    plt.ylabel("Predict")
    plt.title('Confusion Matrix')

#Save the plot as an artifact  
    plt.savefig('confusion matrix.png') #confusyion matrix.png file local setup mai save ho jaye gi 
    mlflow.log_artifact('confusion matrix.png')
    mlflow.log_artifact(__file__)
    mlflow.sklearn.log_model(dt,"Decision_tree")
    print("accuracy",accuracy)