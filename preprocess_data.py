import numpy as np
KEEP_NAN_COLUMN_PERCENTAGE = 0.5
THREASHOLD= 20

def one_hot(col, categories):
    """Encode a categorical column as one-hot vectors.

    Use this to turn a column of category labels into a binary matrix,
    with one column per entry in `categories`.

    Args:
        col (np.array): shape (N,), categorical values.
        categories (list): the K unique categories, in output column order.

    Returns:
        np.array: shape (N, K), where entry [i, j] is 1 if col[i] == categories[j], else 0.
    """
    result = np.zeros((len(col), len(categories)))
    for i in range (len(categories)):
        result[:, i]= (col == categories[i])
    return result

def preprocess(x_train, x_test):
    """Preprocess the train and test features.

    All statistics (medians, modes, means, stds, categories) are computed on
    the training set only and then applied to both sets, so they are
    transformed consistently. Use this before training.

    Args:
        x_train (np.array): shape (N_train, D), training features.
        x_test (np.array): shape (N_test, D), test features.

    Returns:
        tuple: (x_train, x_test), the preprocessed arrays. They have the same
        number of rows as the inputs and the same number of columns as each
        other.
    """

    x_train = x_train.copy()    
    x_test = x_test.copy()
    x_train_final = []
    x_test_final= []
    names = np.genfromtxt("data/dataset/x_train.csv", delimiter=",", max_rows=1, dtype=str)[1:]
    #Nan value more than 0.5 remove and constant columns
    missing_frac = np.isnan(x_train).mean(axis=0)
    n_distinct_values = np.array([len(np.unique(c[~np.isnan(c)])) for c in x_train.T])
    keep_cols = (missing_frac <= 0.5) & (n_distinct_values>1)
    x_train_final = x_train[ :,keep_cols]
    x_test_final= x_test[: , keep_cols]
    names= names[keep_cols]
    n_features_final = x_train_final.shape[1]
    #Define if contous or categorie
    categorical =  []
    continuous = []
    categorical_name =  []
    continuous_name = []
    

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
    for col in categorical:
        column_of_categorie = x_train_final[:, col]
        valid = ~ np.isnan(column_of_categorie)
        labels, counts = np.unique(column_of_categorie[valid], return_counts= True)
        mode = labels[np.argmax(counts)]
        x_train_final[np.isnan(x_train_final[:,col]), col]= mode
        x_test_final[np.isnan(x_test_final[:,col]), col]= mode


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

    for j in categorical:
        categories = np.unique(x_train_final[:, j])[1:] #skip first car peut etre trouver a patrir du reste
        blocks_train.append(one_hot(x_train_final[:, j], categories=categories))
        blocks_test.append(one_hot(x_test_final[:, j], categories=categories))
    x_train_final = np.concatenate(blocks_train, axis=1)
    x_test_final = np.concatenate(blocks_test, axis=1)

    
    return x_train_final, x_test_final


if __name__ == "__main__":      
    from helpers import load_csv_data
    x_train, x_test, y_train, train_ids, test_ids = load_csv_data("data/dataset/", sub_sample=True)
    x_train_final, x_test_final = preprocess(x_train, x_test,)
    print("NaN left:", np.isnan(x_train_final).sum(), np.isnan(x_test_final).sum())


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
