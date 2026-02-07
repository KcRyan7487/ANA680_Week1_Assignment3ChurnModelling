#!/usr/bin/env python
# coding: utf-8

# In[12]:


import os
os.getcwd()


# In[13]:


import pandas as pd
from pathlib import Path
try:
    # Running as a script (.py)
    PROJECT_ROOT = Path(__file__).resolve().parents[1]   #Step up a level outside of my models folder to the project's root folder
    DATA_PATH = PROJECT_ROOT / "Data" / "Churn_Modelling.csv"

except NameError:
    # It'll throw an error on __file__ if running in a notebook (.ipynb) so then just set it the way it was working before
    DATA_PATH = Path("Data/Churn_Modelling.csv")

data = pd.read_csv(
    DATA_PATH,
    #header=None, #Now this assignment's data file has headers so no need for these optional arguments
    #names=column_names #Now this assignment's data file headers so no need for these optional arguments
)
print("DATA_PATH:", DATA_PATH)
print("Shape:", data.shape)

data.head()


# In[14]:


import pandas as pd
import numpy as np

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.metrics import confusion_matrix, accuracy_score

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense


# In[15]:


# Ah, good... appears that we don't have any issues of data missingness
data.info()
data["Exited"].value_counts()
data.isna().sum().sort_values(ascending=False).head(10)


# In[16]:


# Drop the fields which shouldn't have explanatory value such as IDs and names etc... and of course split the target off to y
X = data.drop(columns=["Exited", "RowNumber", "CustomerId", "Surname"])
y = data["Exited"]


# In[22]:


#data.info()
X.info()
y.info()


# In[23]:


categorical_features = ["Geography", "Gender"]
numeric_features = [col for col in X.columns if col not in categorical_features]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", "passthrough", numeric_features),
    ]
)



# Per the assignment instructions we'll go with 20% this time
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# Encode
X_train_encoded = preprocessor.fit_transform(X_train)
X_test_encoded = preprocessor.transform(X_test)

# Scale
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_encoded)
X_test_scaled = scaler.transform(X_test_encoded)


# In[31]:


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.layers import Input

model_name = "3-Layer ANN Churn Classifier"

input_dim = X_train_scaled.shape[1]

ann = Sequential([
    Input(shape=(input_dim,)),
    Dense(16, activation="relu"),
    Dense(16, activation="relu"),
    Dense(1, activation="sigmoid")
])



# In[32]:


ann.compile(
    optimizer="adam",
    loss="binary_crossentropy",
    metrics=["accuracy"]
)


# In[33]:


history = ann.fit(
    X_train_scaled,
    y_train,
    epochs=50,
    batch_size=32,
    verbose=1
)


# In[34]:


y_pred_prob = ann.predict(X_test_scaled)
y_pred = (y_pred_prob >= 0.5).astype(int).ravel()


# In[37]:


# Finally print out our evaluation metrics. Using the accuracy and the confusion matrix again. 
from sklearn.metrics import confusion_matrix, accuracy_score

accuracy = accuracy_score(y_test, y_pred)
conf_matrix = confusion_matrix(y_test, y_pred)

conf_matrix_df = pd.DataFrame(
    conf_matrix,
    index=["Actual: Nonchurn (0)", "Actual: Churn (1)"],
    columns=["Predicted: Nonchurn (0)", "Predicted: Churn (1)"]
)


print(f"{model_name} Accuracy:", accuracy)
print(f"{model_name} Confusion Matrix:")
print(conf_matrix_df)






# In[ ]:





# In[ ]:




