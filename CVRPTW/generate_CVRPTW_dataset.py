"""
This instance generator is adapted from the code provided in the following paper:

Queiroga, Eduardo, et al. (2022). "10,000 optimal CVRP solutions for testing machine learning-based heuristics."

The original code and dataset are available at:
http://vrp.galgos.inf.puc-rio.br/media/com_vrp/instances/Vrp-Set-XML100.zip
"""


import sys, math, os, random
import argparse
import numpy as np
import torch
from CVRPTWProblemDef import get_random_problems_from_data
import tqdm



def distance(x, y):
    return math.sqrt((x[0] - y[0]) ** 2 + (x[1] - y[1]) ** 2)


def generate_instance(n, rootPos, custPos, demandType, instanceID, avgRouteSize, random):


    # constants
    maxCoord = 1000
    decay = 40

    if demandType > 7:
        print("Demant type out of range!")
        exit(0)


    nSeeds = random.randint(2, 6)

    In = {1: (3, 5), 2: (5, 8), 3: (8, 12), 4: (12, 16), 5: (16, 25), 6: (25, 50)}
    if avgRouteSize > 6:
        print("Average route size out of range!")
        exit(0)
    r = random.uniform(In[avgRouteSize][0], In[avgRouteSize][1])

    # change '02d' if you need more than two digits (e.g. with '03d' you can index from 001 to 999)
    instanceName = 'XML' + str(n) + '_' + str(rootPos) + str(custPos) + str(demandType) + str(avgRouteSize) + '_' + format(
        instanceID, '02d')

    pathToWrite = instanceName + '.vrp'

    depot = (-1, -1)  # depot position
    S = set()  # set of coordinates for the customers

    x_, y_ = (-1, -1)
    # Root positioning
    if rootPos == 1:
        x_ = random.randint(0, maxCoord)
        y_ = random.randint(0, maxCoord)
    elif rootPos == 2:
        x_ = y_ = int(maxCoord / 2.0)
    elif rootPos == 3:
        x_ = y_ = 0
    else:
        print("Depot Positioning out of range!")
        exit(0)
    depot = (x_, y_)

    # Customer positioning
    nRandCust = -1
    if custPos == 3:
        nRandCust = int(n / 2.0)
    elif custPos == 2:
        nRandCust = 0
    elif custPos == 1:
        nRandCust = n
        nSeeds = 0
    else:
        print("Costumer Positioning out of range!")
        exit(0)

    nClustCust = n - nRandCust

    # Generating random customers
    for i in range(1, nRandCust + 1):
        x_ = random.randint(0, maxCoord)
        y_ = random.randint(0, maxCoord)
        while (x_, y_) in S or (x_, y_) == depot:
            x_ = random.randint(0, maxCoord)
            y_ = random.randint(0, maxCoord)
        S.add((x_, y_))

    nS = nRandCust

    seeds = []
    # Generation of the clustered customers
    if nClustCust > 0:
        if nClustCust < nSeeds:
            print("Too many seeds!")
            exit(0)

        # Generate the seeds
        for i in range(nSeeds):
            x_ = random.randint(0, maxCoord)
            y_ = random.randint(0, maxCoord)
            while (x_, y_) in S or (x_, y_) == depot:
                x_ = random.randint(0, maxCoord)
                y_ = random.randint(0, maxCoord)
            S.add((x_, y_))
            seeds.append((x_, y_))
        nS = nS + nSeeds

        # Determine the seed with maximum sum of weights (w.r.t. all seeds)
        maxWeight = 0.0
        for i, j in seeds:
            w_ij = 0.0
            for i_, j_ in seeds:
                w_ij += 2 ** (-distance((i, j), (i_, j_)) / decay)
            if w_ij > maxWeight:
                maxWeight = w_ij

        norm_factor = 1.0 / maxWeight

        # Generate the remaining customers using Accept-reject method
        while nS < n:
            x_ = random.randint(0, maxCoord)
            y_ = random.randint(0, maxCoord)
            while (x_, y_) in S or (x_, y_) == depot:
                x_ = random.randint(0, maxCoord)
                y_ = random.randint(0, maxCoord)

            weight = 0.0
            for i_, j_ in seeds:
                weight += 2 ** (-distance((x_, y_), (i_, j_)) / decay)
            weight *= norm_factor
            rand = random.uniform(0, 1)

            if rand <= weight:  # Will we accept the customer?
                S.add((x_, y_))
                nS = nS + 1

    V = [depot] + list(S)  # set of vertices (from now on, the ids are defined)

    # Demands
    demandMinValues = [1, 1, 5, 1, 50, 1, 51, 50, 1]
    demandMaxValues = [1, 10, 10, 100, 100, 50, 100, 100, 10]
    demandMin = demandMinValues[demandType - 1]
    demandMax = demandMaxValues[demandType - 1]
    demandMinEvenQuadrant = 51
    demandMaxEvenQuadrant = 100
    demandMinLarge = 50
    demandMaxLarge = 100
    largePerRoute = 1.5
    demandMinSmall = 1
    demandMaxSmall = 10

    D = []  # demands
    sumDemands = 0
    maxDemand = 0

    for i in range(2, n + 2):
        j = int((demandMax - demandMin + 1) * random.uniform(0, 1) + demandMin)
        if demandType == 6:
            if (V[i - 1][0] < maxCoord / 2.0 and V[i - 1][1] < maxCoord / 2.0) or (
                    V[i - 1][0] >= maxCoord / 2.0 and V[i - 1][1] >= maxCoord / 2.0):
                j = int((demandMaxEvenQuadrant - demandMinEvenQuadrant + 1) * random.uniform(0, 1) + demandMinEvenQuadrant)
        if demandType == 7:
            if i < (n / r) * largePerRoute:
                j = int((demandMaxLarge - demandMinLarge + 1) * random.uniform(0, 1) + demandMinLarge)
            else:
                j = int((demandMaxSmall - demandMinSmall + 1) * random.uniform(0, 1) + demandMinSmall)
        D.append(j)
        if j > maxDemand:
            maxDemand = j
        sumDemands = sumDemands + j

    # Generate capacity
    capacity = -1
    if sumDemands == n:
        capacity = math.floor(r)
    else:
        capacity = max(maxDemand, math.ceil(r * sumDemands / n))

    k = math.ceil(sumDemands / float(capacity))

    if demandType != 6:
        random.shuffle(D)
    D = [0] + D

    return [V, D, capacity]


help = """

n (number of customers)

Depot positioning
    1 = Random				
    2 = Centered	# x			
    3 = Cornered				

Customer positioning
    1 = Random	# (x)			
    2 = Clustered	# x			
    3 = Random-clustered		

Demand distribution	
    1 = Unitary		
    2 = Small, large var	# x	
    3 = Small, small var		
    4 = Large, large var		
    5 = Large, small var		
    6 = Large, depending on quadrant	# x
    7 = Few large, many small

Average route size
    1 = Very short
    2 = Short
    3 = Medium # x
    4 = Long
    5 = Very long
    6 = Ultra long

Output: instance file XML<n>_<depotPos><custPos><demandType><avgRouteSize>_<instanceID>.vrp

For more details about the generation process read:
    Uchoa et al (2017). New benchmark instances for the Capacitated Vehicle Routing Problem. European Journal of Operational Research
    Queiroga, Eduardo, et al. (2022). 10,000 optimal CVRP solutions for testing machine learning based heuristics.
    """


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--filename", help="Filename of the dataset to create (ignores datadir)")
    parser.add_argument("--problem", default="CVRPTW", help="CVRP or CVRPTW)")
    parser.add_argument("--data_dir", default='data', help="Create datasets in data_dir/problem (default 'data')")
    parser.add_argument("--name", type=str, required=True, help="Name to identify dataset")
    parser.add_argument("--dataset_size", type=int, default=10000, help="Size of the dataset")
    parser.add_argument('--n', type=int, default=[20, 50, 100],
                        help="Sizes of problem instances (default 20, 50, 100)")
    parser.add_argument('--seed', type=int, default=0, help="Random seed")

    parser.add_argument('--depot_pos', type=int, default=2)
    parser.add_argument('--cus_pos', type=int, default=2)
    parser.add_argument('--demand_dis', type=int, default=2)
    parser.add_argument('--capacity', type=int, default=-1)

    opts = parser.parse_args()

    os.makedirs(opts.data_dir, exist_ok=True)

    if opts.filename is None:
        filename = os.path.join(opts.data_dir, "{}{}_{}_{}T_seed{}_v2_c{}_p{}.pt".format(opts.problem, opts.n, opts.name, opts.dataset_size//1000, opts.seed, opts.capacity, opts.cus_pos))
    else:
        filename = opts.filename

    random.seed(opts.seed)
    torch.manual_seed(opts.seed)

    depot_xy_list = []
    node_xy_list = []
    demand_list = []
    capacity_list = []

    for i in tqdm.tqdm(range(opts.dataset_size)):
        inst = generate_instance(opts.n, opts.depot_pos, opts.cus_pos, opts.demand_dis, 0, 3, random)
        xy = torch.IntTensor(inst[0])[None]
        depot_xy_list.append(xy[:, 0])
        node_xy_list.append(xy[0, 1:])
        demand_list.append(torch.IntTensor(inst[1])[1:])
        capacity_list.append(inst[2])

    depot_xy = torch.stack(depot_xy_list, dim=0)
    node_xy = torch.stack(node_xy_list, dim=0)
    demand = torch.stack(demand_list, dim=0)
    capacity = torch.IntTensor(capacity_list)

    if opts.capacity > 0:
        capacity = torch.IntTensor([opts.capacity]).expand_as(capacity)

    if opts.problem == "CVRPTW":

        depot_xy, node_xy, node_demand, depot_tw, node_tw, service_duration = get_random_problems_from_data(depot_xy, node_xy, demand)

        torch.save({
            'depot_xy': depot_xy,
            'node_xy': node_xy,
            'node_demand': demand,
            'depot_tw': depot_tw,
            'node_tw': node_tw,
            'service_duration': service_duration,
            'capacity': capacity,
            'grid_size': 1000
        }, filename)

    elif opts.problem == "CVRP":


        torch.save({
            'depot_xy': depot_xy,
            'node_xy': node_xy,
            'node_demand': demand,
            'capacity': capacity,
            'grid_size': 1000
        }, filename)
