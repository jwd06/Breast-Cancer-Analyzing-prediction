import pandas as pd 

#read the dataset
data = pd.read_csv("Breast_Cancer.csv")
#strip whitespaces 
data.columns = data.columns.str.strip()
#columns to drop from the dataset
columns_to_drop = ["differentiate", "Survival Months"]
#modified data
data = data.drop(columns=columns_to_drop)
#turning dead or alive to binary 
data["Status"] = data["Status"].map({"Alive" : 1, "Dead" : 0})
#convert grade to number
data["Grade"] = data["Grade"].astype(str).str.strip().replace({"anaplastic; Grade IV": "4"}).astype(int)
#x-axis and y-axis
y = data["Status"]
x = data.drop(columns="Status")


print(data.head(10))
print(data.shape)
print(data["Status"].value_counts())
