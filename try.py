from sklearn.linear_model import LinearRegression
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from mt_genepro.mt import MultiTreeIndividual
import numpy as np

from mt_genepro.evo import Evolution
from mt_genepro.selection import tournament_selection
from mt_genepro.node_impl import Plus, Minus, Times, Div, Square, Feature, Constant

np.random.seed(42)

# Load dataset
data = load_diabetes()
X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


def fitness_function(multitree: MultiTreeIndividual) -> float:
    Z_train = multitree.predict(X_train)
    # y_pred is (num_samples, num_trees)
    linear_model = LinearRegression()
    linear_model.fit(Z_train, y_train)
    y_pred = linear_model.predict(Z_train)
    return r2_score(y_train, y_pred)


max_num_trees = X.shape[1]  # max number of trees equal to num features
mt_specific_internal_nodes = []
mt_specific_leaf_nodes = []
for i in range(max_num_trees):
    mt_specific_internal_nodes.append([Plus(), Minus(), Times(), Div(), Square()])
    mt_specific_leaf_nodes.append(
        [Feature(i), Constant()]
    )  # this enforces that each tree uses a specific feature

evo = Evolution(
    pop_size=256,
    max_gens=20,
    fitness_function=fitness_function,
    min_num_trees=1,
    max_num_trees=1,
    mt_specific_internal_nodes=mt_specific_internal_nodes,
    mt_specific_leaf_nodes=mt_specific_leaf_nodes,
    selection={"fun": tournament_selection, "tournament_size": 8 // 4},
    verbose=True,
)

evo.evolve()

best = evo.best_of_gens[-1]
print("Best individual's number of trees:", len(best.trees))
print("Best individual's fitness:", evo.best_of_gens[-1].fitness)
print("All trees: ")
print(best)