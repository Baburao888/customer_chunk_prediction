# Telecom Customer Churn Prediction
# Logistic Regression


import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import LabelEncoder

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score, confusion_matrix



# -----------------------------
# 1. Load Dataset Function
# -----------------------------

def load_data():

    data = {

        "Tenure":[2,50,10,60,24,5,15,45,30,8],

        "MonthlyCharges":[70,40,80,30,60,90,75,50,65,95],

        "Contract":[
            "Month-to-month",
            "Two year",
            "Month-to-month",
            "Two year",
            "One year",
            "Month-to-month",
            "Month-to-month",
            "Two year",
            "One year",
            "Month-to-month"
        ],

        "InternetService":[
            "Fiber",
            "DSL",
            "Fiber",
            "DSL",
            "Fiber",
            "Fiber",
            "DSL",
            "DSL",
            "Fiber",
            "Fiber"
        ],

        "Churn":[
            "Yes",
            "No",
            "Yes",
            "No",
            "No",
            "Yes",
            "Yes",
            "No",
            "No",
            "Yes"
        ]

    }


    df = pd.DataFrame(data)

    return df



# -----------------------------
# 2. Preprocessing Function
# -----------------------------

def preprocess_data(df):

    contract_encoder = LabelEncoder()

    internet_encoder = LabelEncoder()

    churn_encoder = LabelEncoder()



    df["Contract"] = contract_encoder.fit_transform(
        df["Contract"]
    )


    df["InternetService"] = internet_encoder.fit_transform(
        df["InternetService"]
    )


    df["Churn"] = churn_encoder.fit_transform(
        df["Churn"]
    )


    X = df[
        [
        "Tenure",
        "MonthlyCharges",
        "Contract",
        "InternetService"
        ]
    ]


    y = df["Churn"]



    return X,y,contract_encoder,internet_encoder



# -----------------------------
# 3. Split Data Function
# -----------------------------

def split_data(X,y):

    X_train,X_test,y_train,y_test = train_test_split(

        X,

        y,

        test_size=0.2,

        random_state=42

    )


    return X_train,X_test,y_train,y_test



# -----------------------------
# 4. Train Model Function
# -----------------------------

def train_model(X_train,y_train):

    model = LogisticRegression()


    model.fit(

        X_train,

        y_train

    )


    return model



# -----------------------------
# 5. Evaluate Model Function
# -----------------------------

def evaluate_model(model,X_test,y_test):


    prediction = model.predict(X_test)


    accuracy = accuracy_score(

        y_test,

        prediction

    )


    print("Accuracy:",accuracy)


    print("Confusion Matrix")

    print(

        confusion_matrix(

            y_test,

            prediction

        )

    )



# -----------------------------
# 6. New Customer Prediction
# -----------------------------

def predict_customer(model,
                     contract_encoder,
                     internet_encoder):


    new_customer = pd.DataFrame({

        "Tenure":[5],

        "MonthlyCharges":[90],

        "Contract":[
            contract_encoder.transform(
                ["Month-to-month"]
            )[0]
        ],

        "InternetService":[
            internet_encoder.transform(
                ["Fiber"]
            )[0]
        ]

    })



    prediction = model.predict(
        new_customer
    )


    probability = model.predict_proba(
        new_customer
    )


    print("Prediction:",prediction)


    print("Churn Probability:",
          probability[0][1])



# -----------------------------
# Main Program
# -----------------------------

df = load_data()


X,y,contract_encoder,internet_encoder = preprocess_data(df)


X_train,X_test,y_train,y_test = split_data(X,y)


model = train_model(
    X_train,
    y_train
)


evaluate_model(
    model,
    X_test,
    y_test
)


predict_customer(
    model,
    contract_encoder,
    internet_encoder
)