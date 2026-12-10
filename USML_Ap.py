
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# create transaction dataset
transactions = [
    ['bread', 'milk'],
    ['bread', 'diaper', 'beer', 'eggs'],
    ['milk', 'diaper', 'beer', 'cake'],
    ['bread', 'milk', 'diaper', 'beer'],
    ['bread', 'milk', 'diaper', 'cake']
]

for i, transaction in enumerate(transactions, start=1):
    print(f"Transaction {i}: {transaction}")

encoder = TransactionEncoder()
encoded_array = encoder.fit(transactions).transform(transactions)
df = pd.DataFrame(encoded_array, columns=encoder.columns_)
print(df)

min_support = 0.40
frequent_itemsets = apriori(
    df,
    min_support=min_support,
    use_colnames=True
)

frequent_itemsets['length'] = frequent_itemsets['itemsets'].apply(lambda x: len(x))

# Display the frequent itemsets L1
print("\nfrequent_itemsets L1:")
print(frequent_itemsets[frequent_itemsets['length'] >= 1])

# Display the frequent itemsets L2
print("\nfrequent_itemsets L2:")
print(frequent_itemsets[frequent_itemsets['length'] >= 2])

# Display the frequent itemsets L3
print("\nfrequent_itemsets L3:")
print(frequent_itemsets[frequent_itemsets['length'] >= 3])

# generate the association rules
min_confidence = 0.7
rules = association_rules(
    frequent_itemsets,
    metric="confidence",
    min_threshold=min_confidence
)

print("\nAssociation Rules:")
result = rules[
    [
        'antecedents',
        'consequents',
        'support',
        'confidence',
        'lift'
    ]
].copy()

print(result)

result['antecedents'] = result['antecedents'].apply(lambda x: ', '.join(x))
result['consequents'] = result['consequents'].apply(lambda x: ', '.join(x))

result = result.sort_values(by='confidence', ascending=False)

print(result.round(3).to_string(index=False))

rules_by_lift = result.sort_values(by='lift', ascending=False)

print("\nAssociation Rules Sorted by Lift:")
print(rules_by_lift.round(3).to_string(index=False))

frequent_itemsets.to_csv('frequent_itemsets.csv', index=False)
result.to_csv('association_rules.csv', index=False)

print("the algorithm has been completed successfully and the results have been saved to 'frequent_itemsets.csv' and 'association_rules.csv' files.")
