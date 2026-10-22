import numpy as np
from helpers import load_csv_data
KEEP_NAN_COLUMN_PERCENTAGE = 0.5
THREASHOLD= 20
def preprocess(x_train, x_test):
    x_train = x_train.copy()    
    x_test = x_test.copy()
    x_train_final = []
    x_test_final= []
    #Nan value more than 0.5 remove 
    missing_frac = np.isnan(x_train).mean(axis=0)
    keep_cols = missing_frac <= 0.5
    x_train_final = x_train[ :,keep_cols]
    x_test_final= x_test[: , keep_cols]
    #const column removed
    n_features_final = x_train_final.shape[1]
    #Define if contous or categorie
    categorical =  []
    continuous = []
    categorical_name =  []
    continuous_name = []
    names = np.genfromtxt("data/dataset/x_train.csv", delimiter=",", max_rows=1, dtype=str)[1:]

    for i in range(n_features_final):
        col = x_train_final[:, i] 
        val = col[~ np.isnan(col)] # keep only not Nan values
        all_val = np.unique(val)
        nb_distinct = len(all_val)
        if nb_distinct<THREASHOLD: 
            categorical.append(i)
            categorical_name.append(names[i])
        else:
            continuous.append(i)
            continuous_name.append(names[i])


    #Change all Nan in some value 
    #Continuous features: use the median
    if len(continuous)>0:
        med = np.nanmedian( x_train_final[:, continuous], axis=0) # ignore Nan value
        for j, col_index in enumerate(continuous):
            x_train_final[np.isnan(x_train_final[:,col_index]), col_index]= med[j]
            x_test_final[np.isnan(x_test_final[:,col_index]), col_index]= med[j]


    #Categorical features: use the mode
    if len(categorical)> 0:
        for col in categorical:
            row = x_train_final[:, col]
            valid = ~ np.isnan(row)
            labels, counts = np.unique(valid, return_counts= True)
            mode = labels[np.argmax(counts)]
            x_train_final[np.isnan(x_train_final[:,col]), col]= mode
            x_test_final[np.isnan(x_test_final[:,col]), col]= mode

    print("NaN after step 4 -> train:", np.isnan(x_train_final).sum(), "| test:", np.isnan(x_test_final).sum())
    print("columns still containing NaN:", np.where(np.isnan(x_train_final).any(axis=0))[0])

    #standardize the contnous column
    blocks_train, blocks_test = [], []
    if continuous:
        mean = x_train_final[:, continuous].mean(axis= 0)
        std = x_train_final[:, continuous].std(axis= 0)
        for i in range(len(std)):
            if std[i] == 0:
                std[i]= 1
        blocks_train.append(( x_train_final[:, continuous] -mean)/std)
        blocks_test.append((x_test_final[:, continuous] -mean)/std)
    x_train_final = np.concatenate(blocks_train, axis=1)
    x_test_final = np.concatenate(blocks_test, axis=1)

    
    return x_train_final, x_test_final

#test the process method  sera enlever a la fin  

x_train, x_test, y_train, train_ids, test_ids = load_csv_data("data/dataset/")

x_train_final, x_test_final = preprocess(x_train, x_test)



print("Original train:", x_train.shape)
print("Processed train:", x_train_final.shape)

print("Original test:", x_test.shape)
print("Processed test:", x_test_final.shape)

# 2. Check remaining NaN values
print("NaN in train:", np.isnan(x_train_final).sum())
print("NaN in test:", np.isnan(x_test_final).sum())

# 3. Check for infinite values
print("Infinite values in train:", np.isinf(x_train_final).sum())
print("Infinite values in test:", np.isinf(x_test_final).sum())

# 4. Check the number of features matches
assert x_train_final.shape[1] == x_test_final.shape[1]

# 5. Check there are no NaN or infinite values
assert np.all(np.isfinite(x_train_final))
assert np.all(np.isfinite(x_test_final))

print("All basic preprocessing checks passed!")
