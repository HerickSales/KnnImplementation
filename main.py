import pandas as pd 
import numpy as np 
from collections import Counter
dataset = pd.read_csv('./archive/user_behavior_dataset.csv')
#Entendendo dados
print(dataset.info())
print("***************************************")
print(dataset.value_counts())
print("***************************************")
print(dataset.head())
print("***************************************")

#dropando inuteis
dataset = dataset.drop(columns=['User ID'])
#Tratando categoricos 
dataset_encoded = pd.get_dummies(dataset, columns=['Device Model'])

#verificando categoricos com valores binarios
print(dataset['Device Model'].unique())
print(dataset['Gender'].unique())
print(dataset['Operating System'].unique())

dataset_encoded['Gender'] = dataset_encoded['Gender'].map({'Male':0, 'Female':1 })
dataset_encoded['Operating System'] = dataset_encoded['Operating System'].map({'iOS':0, 'Android':1 })

#parse bool to int

bool_columns = dataset_encoded.select_dtypes(include='bool').columns
dataset_encoded[bool_columns] = dataset_encoded[bool_columns].astype(int)

print(dataset_encoded.head())


#def to min max transform1 
def min_max_transf(current, max_val , min_val ):
    return (current - min_val) / (max_val- min_val)
    

X = dataset_encoded.drop(columns=['User Behavior Class'])
Y= dataset_encoded['User Behavior Class']
# dividindo treino x teste

for col in X:
    max_val = X[col].max()
    min_val = X[col].min()
    X[col] = X[col].apply(lambda current: min_max_transf(current, max_val, min_val))

print(X.head())


#def to separete train & test
def separate(X, Y, percent,random_state ):
    train_size = int(len (X)* percent)
    np.random.seed(random_state)
    indexes  = np.random.permutation(len(X))
    train_indexes = indexes[:train_size]
    test_indexes =  indexes[train_size:]

    x_train = X.iloc[train_indexes]
    x_test = X.iloc[test_indexes]
    y_train = Y.iloc[train_indexes]
    y_test = Y.iloc[test_indexes]

    return x_train, x_test, y_train, y_test

x_train , x_test, y_train, y_test = separate(X, Y, 0.75, 42)

#def to calculate distance 

def distance(row1, row2):
    acc = 0.0
    for i in range(len(row1)):
        diff = row1[i] - row2[i]
        acc += diff * diff
    
    calculated_distance = np.sqrt(acc)
    #print(f"distancia calculada: {calculated_distance}")
    return calculated_distance


#calculate Y value 

def fit(X, Y, target):
    distances = []
    
    for i in range(len(X)):
        euclidean = distance(X.iloc[i].values, target)
        distances.append({'distance': euclidean, 'index': i})
    
    distances.sort(key=lambda x: x['distance'])
    
    k1 = distances[:1]
    k3 = distances[:3]
    k5 = distances[:5]
    k7 = distances[:7]
    k9 = distances[:9]

    k1_labels = [Y.iloc[item['index']] for item in k1]
    k3_labels = [Y.iloc[item['index']] for item in k3]
    k5_labels = [Y.iloc[item['index']] for item in k5]
    k7_labels = [Y.iloc[item['index']] for item in k7]
    k9_labels = [Y.iloc[item['index']] for item in k9]


    k1_common = Counter(k1_labels).most_common(1)[0][0]
    k3_common = Counter(k3_labels).most_common(1)[0][0]
    k5_common = Counter(k5_labels).most_common(1)[0][0]
    k7_common = Counter(k7_labels).most_common(1)[0][0]
    k9_common = Counter(k9_labels).most_common(1)[0][0]
    print(f"k1={k1_common}, k3={k3_common}, k5={k5_common}, k7={k7_common}, k9={k9_common}")

    return k1_common, k3_common, k5_common, k7_common, k9_common


def calculate_metrics(x_test, y_test, x_train, y_train):
    test_size = len(x_test)
    corrects = [0, 0, 0, 0, 0]
    
    for i in range(len(x_test)):
        target = x_test.iloc[i].values
        k1, k3, k5, k7, k9 = fit(x_train, y_train, target)
        print(f"O correto é {y_test.iloc[i]}")
        print("*************linha classificada ****************")
        if y_test.iloc[i] == k1:
            corrects[0] += 1
        
        if y_test.iloc[i] == k3:
            corrects[1] += 1
        
        if y_test.iloc[i] == k5:
            corrects[2] += 1
        
        if y_test.iloc[i] == k7:
            corrects[3] += 1
        
        if y_test.iloc[i] == k9:
            corrects[4] += 1
    
    # Calcular e imprimir acurácias
    acc_k1 = (corrects[0] / test_size) * 100
    acc_k3 = (corrects[1] / test_size) * 100
    acc_k5 = (corrects[2] / test_size) * 100
    acc_k7 = (corrects[3] / test_size) * 100
    acc_k9 = (corrects[4] / test_size) * 100
    
    print(f"Acurácia para k=1: {acc_k1:.2f}%")
    print(f"Acurácia para k=3: {acc_k3:.2f}%")
    print(f"Acurácia para k=5: {acc_k5:.2f}%")
    print(f"Acurácia para k=7: {acc_k7:.2f}%")
    print(f"Acurácia para k=9: {acc_k9:.2f}%")
    

calculate_metrics(x_test, y_test, x_train, y_train)