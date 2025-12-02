from mt_genepro.node import Node
from mt_genepro.variation import generate_random_tree
import numpy as np


class MultiTreeIndividual:
    def __init__(
        self,
        tree_specific_internal_nodes: list[list[Node]],
        tree_specific_leaf_nodes: list[list[Node]],
        min_num_trees: int = 1,
        max_num_trees: int = 10,
        init_max_depth: int = 4,
    ):
        """
        Initializes a MultiTreeIndividual

        Parameters
        ----------
        min_num_trees : int
          minimum number of trees in the individual
        max_num_trees : int
          maximum number of trees in the individual
        """
        self.fitness = -np.inf
        self.trees = []
        self.tree_specific_internal_nodes = tree_specific_internal_nodes
        self.tree_specific_leaf_nodes = tree_specific_leaf_nodes
        self.min_num_trees = min_num_trees
        self.max_num_trees = max_num_trees
        self.init_max_depth = init_max_depth

    def initialize_random(
        self,
    ) -> None:
        """
        Initializes the individual with a random number of trees using the provided tree generator

        Parameters
        ----------
        tree_generator : callable
          a function that generates and returns a random tree
        """
        num_trees = np.random.randint(self.min_num_trees, self.max_num_trees + 1)
        self.trees = []
        for i in range(num_trees):
            new_tree = generate_random_tree(
                self.tree_specific_internal_nodes[i],
                self.tree_specific_leaf_nodes[i],
                max_depth=self.init_max_depth,
            )
            self.trees.append(new_tree)

    def add_tree(self, tree):
        """
        Adds a tree to the individual

        Parameters
        ----------
        tree : Node
          the tree to be added
        """
        if len(self.trees) < self.max_num_trees:
            self.trees.append(tree)
        else:
            raise ValueError("Cannot add more trees, maximum limit reached.")

    def remove_tree(self, index):
        """
        Removes a tree from the individual by index

        Parameters
        ----------
        index : int
          the index of the tree to be removed
        """
        if len(self.trees) > self.min_num_trees:
            self.trees.pop(index)
        else:
            raise ValueError("Cannot remove tree, minimum limit reached.")

    def add_random_tree(self):
        """
        Adds a random tree to the individual
        """
        if len(self.trees) < self.max_num_trees:
            new_tree = generate_random_tree(
                self.tree_specific_internal_nodes[len(self.trees)],
                self.tree_specific_leaf_nodes[len(self.trees)],
                max_depth=self.init_max_depth,
            )
            self.trees.append(new_tree)
        else:
            raise ValueError("Cannot add more trees, maximum limit reached.")

    def remove_random_tree(self):
        """
        Removes a random tree from the individual
        """
        if len(self.trees) > self.min_num_trees:
            index = np.random.randint(0, len(self.trees))
            self.trees.pop(index)
        else:
            raise ValueError("Cannot remove tree, minimum limit reached.")

    def predict(self, X):
        """
        Returns each's tree prediction as a NxM matrix, where N is the number of observations and M the number of trees
        """
        preds = [tree(X) for tree in self.trees]
        return np.column_stack(preds)
    
    def __call__(self, X: np.ndarray) -> np.ndarray:
        return self.predict(X)
    
    def __str__(self) -> str:
        return [tree.get_readable_repr() for tree in self.trees].__str__()
    
    def __len__(self) -> int:
        return sum([len(tree) for tree in self.trees])
