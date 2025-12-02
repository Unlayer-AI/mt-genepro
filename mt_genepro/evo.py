from typing import Callable

import numpy as np
from numpy.random import random as randu
from numpy.random import randint as randi
from numpy.random import choice as randc
from numpy.random import shuffle
import time, inspect
from copy import deepcopy
from joblib.parallel import Parallel, delayed

from mt_genepro import mt
from mt_genepro.mt import MultiTreeIndividual
from mt_genepro.node import Node
from mt_genepro.variation import (
    generate_random_tree,
    subtree_crossover,
    subtree_mutation,
    one_point_mutation,
    coeff_mutation,
)
from mt_genepro.selection import tournament_selection


class Evolution:
    """
    Class concerning the overall evolution process.

    Parameters
    ----------
    fitness_function : function
      the function used to evaluate the quality of evolving trees, should take a MultiTreeIndividual and return a float; higher fitness is better

    internal_nodes : list
      list of Node objects to be used as internal nodes for the trees (e.g., [Plus(), Minus(), ...])

    leaf_nodes : list
      list of Node objects to be used as leaf nodes for the trees (e.g., [Feature(0), Feature(1), Constant(), ...])

    pop_size : int, optional
      the population size (default is 256)

    min_num_trees : int, optional
      the minimal number of trees in each individual (default is 1)

    max_num_trees : int, optional
      the maximal number of trees in each individual (default is 5)

    init_max_depth : int, optional
      the maximal depth trees can have at initialization (default is 4)

    max_tree_size : int, optional
      the maximal number of nodes trees can have during the entire evolution (default is 64)



    tree_level_crossovers : list, optional
      list of dictionaries that contain: "fun": crossover functions to be called, "rate": rate of applying crossover, "kwargs" (optional): kwargs for the chosen crossover function (default is [{"fun":subtree_crossover, "rate": 0.75}])

    tree_level_mutations : list, optional
      similar to `crossovers`, but for mutation (default is [{"fun":subtree_mutation, "rate": 0.75}])

    coeff_opts : list, optional
      similar to `crossovers`, but for coefficient optimization (default is [{"fun":coeff_mutation, "rate": 1.0}])

    selection : dict, optional
      dictionary that contains: "fun": function to be used to select promising parents, "kwargs": kwargs for the chosen selection function (default is {"fun":tournament_selection,"kwargs":{"tournament_size":4}})

    max_evals : int, optional
      termination criterion based on a maximum number of fitness function evaluations being reached (default is None)

    max_gens : int, optional
      termination criterion based on a maximum number of generations being reached (default is 100)

    max_time: int, optional
      termination criterion based on a maximum runtime being reached (default is None)

    n_jobs : int, optional
      number of jobs to use for parallelism (default is 4)

    verbose : bool, optional
      whether to log information during the evolution (default is False)

    Attributes
    ----------
    All of the parameters, plus the following:

    population : list
      list of Node objects that are the root of the trees being evolved

    num_gens : int
      number of generations

    num_evals : int
      number of evaluations

    start_time : time
      start time

    elapsed_time : time
      elapsed time

    best_of_gens : list
      list containing the best-found tree in each generation; note that the entry at index 0 is the best at initialization
    """

    def __init__(
        self,
        # required settings
        fitness_function: Callable[[MultiTreeIndividual], float],
        mt_specific_internal_nodes: list[list[Node]],
        mt_specific_leaf_nodes: list[list[Node]],
        # optional evolution settings
        pop_size: int = 256,
        min_num_trees: int = 1,
        max_num_trees: int = 5,
        init_max_depth: int = 4,
        max_depth: int = 4,
        max_tree_size: int = 64,
        mt_prob_add_tree: float = 0.05,
        mt_prob_remove_tree: float = 0.01,
        mt_prob_crossover_tree: float = 0.1,
        t_prob_subtree_crossover: float = 0.24,
        t_prob_subtree_mutation: float = 0.30,
        t_prob_one_point_mutation: float = 0.30,
        t_prob_coeff_mutation: float = 0.5,
        selection: dict = {
            "fun": tournament_selection,
            "kwargs": {"tournament_size": 8},
        },
        # termination criteria
        max_evals: int = None,
        max_gens: int = 100,
        max_time: int = None,
        # other
        n_jobs: int = 4,
        verbose: bool = False,
    ):

        # set parameters as attributes
        _, _, _, values = inspect.getargvalues(inspect.currentframe())
        for arg, val in values.items():
            setattr(self, arg, val)

        # same for selection
        if "kwargs" not in selection:
            selection["kwargs"] = dict()

        # assert that probabilities of variation sum to 1
        assert (
            0.0
            + mt_prob_add_tree
            + mt_prob_remove_tree
            + mt_prob_crossover_tree
            + t_prob_subtree_crossover
            + t_prob_subtree_mutation
            + t_prob_one_point_mutation
            == 1.0
        ), "tree-level variation probabilities must sum to 1"

        # initialize some state variables
        self.population = list()
        self.num_gens = 0
        self.num_evals = 0
        self.start_time, self.elapsed_time = 0, 0
        self.best_of_gens = list()

    def _must_terminate(self) -> bool:
        """
        Determines whether a termination criterion has been reached

        Returns
        -------
        bool
          True if a termination criterion is met, else False
        """
        self.elapsed_time = time.time() - self.start_time
        if self.max_time and self.elapsed_time >= self.max_time:
            return True
        elif self.max_evals and self.num_evals >= self.max_evals:
            return True
        elif self.max_gens and self.num_gens >= self.max_gens:
            return True
        return False

    def _initialize_population(self):
        """
        Generates a random initial population and evaluates it
        """
        # initialize the population
        self.population = []
        for _ in range(self.pop_size):
            mt = MultiTreeIndividual(
                tree_specific_internal_nodes=self.mt_specific_internal_nodes,
                tree_specific_leaf_nodes=self.mt_specific_leaf_nodes,
                min_num_trees=self.min_num_trees,
                max_num_trees=self.max_num_trees,
                init_max_depth=self.init_max_depth,
            )
            mt.initialize_random()
            self.population.append(mt)

        # evaluate the trees and store their fitness
        fitnesses = []
        for mt in self.population:
            fitnesses.append(self.fitness_function(mt))
        # fitnesses = Parallel(n_jobs=self.n_jobs)(
        #    delayed(self.fitness_function)(mt) for mt in self.population
        # )
        for i in range(self.pop_size):
            self.population[i].fitness = fitnesses[i]
        # store eval cost
        self.num_evals += self.pop_size
        # store best at initialization
        best = self.population[np.argmax([mt.fitness for mt in self.population])]
        self.best_of_gens.append(deepcopy(best))

    def generate_offspring_struct(
        self,
        mt: MultiTreeIndividual,
        parents: list[MultiTreeIndividual],
    ) -> MultiTreeIndividual:
        """Creates an offspring from the given mt

        Args:
            mt (MultiTreeIndividual): the parent individual
            parents (list[MultiTreeIndividual]): the list of other parent individuals for crossover operations

        Returns:
            MultiTreeIndividual: the offspring individual
        """
        # create a copy of the individual to be modified
        mt = deepcopy(mt)
        prob_change = randu()
        cumul_prob = 0
        # decide whether to add a tree
        if (
            len(mt.trees) < mt.max_num_trees
            and prob_change < cumul_prob + self.mt_prob_add_tree
        ):
            mt.add_random_tree()
            return mt
        cumul_prob += self.mt_prob_add_tree
        # decide whether to remove a tree
        if (
            len(mt.trees) > mt.min_num_trees
            and prob_change < cumul_prob + self.mt_prob_remove_tree
        ):
            mt.remove_random_tree()
            return mt
        cumul_prob += self.mt_prob_remove_tree
        # decide whether to perform mt-level or tree-level crossover
        if (
            prob_change < cumul_prob + self.mt_prob_crossover_tree
            or prob_change
            < cumul_prob + self.mt_prob_crossover_tree + self.t_prob_subtree_crossover
        ):
            if len(parents) > 0:
                # pick index
                idx = randi(0, len(mt.trees))
                # filter other parents to those that have such a tree
                eligible_parents = [p for p in parents if len(p.trees) > idx]
                if len(eligible_parents) > 0:
                    other_mt = randc(eligible_parents)
                    other_tree = deepcopy(other_mt.trees[idx])
                    if prob_change < cumul_prob + self.mt_prob_crossover_tree:
                        # perform mt-level crossover
                        mt.trees[idx] = other_tree
                        return mt
                    elif (
                        prob_change
                        < cumul_prob
                        + self.mt_prob_crossover_tree
                        + self.t_prob_subtree_crossover
                    ):  # perform tree-level crossover
                        mt.trees[idx] = subtree_crossover(
                            tree=mt.trees[idx],
                            donor=other_tree,
                        )
                        return mt
        cumul_prob += self.mt_prob_crossover_tree + self.t_prob_subtree_crossover
        # perform tree-level mutation
        if prob_change < cumul_prob + self.t_prob_subtree_mutation:
            # pick index
            idx = randi(0, len(mt.trees))
            mt.trees[idx] = subtree_mutation(
                tree=mt.trees[idx],
                leaf_nodes=self.mt_specific_leaf_nodes[idx],
                internal_nodes=self.mt_specific_internal_nodes[idx],
                max_depth=self.max_depth,
            )
            return mt
        cumul_prob += self.t_prob_subtree_mutation

        # perform one-point mutation
        idx = randi(0, len(mt.trees))
        mt.trees[idx] = one_point_mutation(
            tree=mt.trees[idx],
            leaf_nodes=self.mt_specific_leaf_nodes[idx],
            internal_nodes=self.mt_specific_internal_nodes[idx],
        )
        return mt

    def generate_offspring(
        self,
        mt: MultiTreeIndividual,
        parents: list[MultiTreeIndividual],
    ) -> MultiTreeIndividual:
        offspring_mt = self.generate_offspring_struct(mt, parents)
        # perform coefficient mutation with some probability
        if randu() < self.t_prob_coeff_mutation:
            for i in range(len(offspring_mt.trees)):
                offspring_mt.trees[i] = coeff_mutation(
                    tree=offspring_mt.trees[i],
                )
        return offspring_mt

    def _perform_generation(self):
        """
        Performs one generation, which consists of parent selection, offspring generation, and fitness evaluation
        """
        # select promising parents
        parents = self.selection["fun"](
            self.population, self.pop_size, **self.selection["kwargs"]
        )
        # generate offspring
        offspring_population = []
        for i in range(self.pop_size):
            # pick individual to be modified
            mt = randc(parents)
            # generate offspring
            offspring = self.generate_offspring(
                mt, [omt for omt in parents if omt != mt]
            )
            offspring_population.append(offspring)

        # evaluate each offspring and store its fitness
        fitnesses = Parallel(n_jobs=self.n_jobs)(
            delayed(self.fitness_function)(mt) for mt in offspring_population
        )
        for i in range(self.pop_size):
            offspring_population[i].fitness = fitnesses[i]
        # store cost
        self.num_evals += self.pop_size
        # update the population for the next iteration
        self.population = offspring_population
        # update info
        self.num_gens += 1
        best = self.population[np.argmax([t.fitness for t in self.population])]
        self.best_of_gens.append(deepcopy(best))

    def evolve(self):
        """
        Runs the evolution until a termination criterion is met;
        first, a random population is initialized, second the generational loop is started:
        every generation, promising parents are selected, offspring are generated from those parents,
        and the offspring population is used to form the population for the next generation
        """
        # set the start time
        self.start_time = time.time()

        self._initialize_population()

        # generational loop
        while not self._must_terminate():
            # perform one generation
            self._perform_generation()
            # log info
            if self.verbose:
                print(
                    "gen: {},\tbest of gen fitness: {:.3f},\tbest of gen size: {}".format(
                        self.num_gens,
                        self.best_of_gens[-1].fitness,
                        len(self.best_of_gens[-1]),
                    )
                )
