import pandas as pd
import numpy as np
import networkx as nx
import sys
from itertools import combinations
from scipy.sparse.csgraph import floyd_warshall
from math import factorial
import itertools

# Check and adjust recursion limit
sys.setrecursionlimit(9000)

def read_connection_matrix(filename):
    """
    Reads the connection matrix from a CSV file and validates that it represents an undirected graph.
    Raises an error if the matrix is not symmetric.
    """
    matrix = pd.read_csv(filename, index_col=0)
    print(f"Processing file: {filename}")
    if not matrix.equals(matrix.T):
        raise ValueError(f"The connection matrix in {filename} is not symmetric.")
    return matrix

def find_odd_degree_vertices(matrix):
    """
    Finds vertices with an odd degree in the graph represented by the adjacency matrix.
    """
    degrees = matrix.sum(axis=1)  # Sum along rows to find degrees
    return [node for node, degree in degrees.items() if degree % 2 != 0]

def compute_shortest_paths_unweighted(matrix, odd_vertices):
    """
    Compute the shortest path lengths and actual paths between all pairs of odd-degree vertices.
    
    Returns:
        distances (dict): Shortest path lengths between odd vertices.
        shortest_paths (dict): Actual shortest paths as lists of nodes.
    """
    G = nx.from_pandas_adjacency(matrix)

    distances = {}
    shortest_paths = {}
    for u in odd_vertices:
        lengths, paths = nx.single_source_dijkstra(G, u)  # Get both distances and paths
        for v in odd_vertices:
            if u != v:
                distances[(u, v)] = lengths[v]
                shortest_paths[(u, v)] = paths[v]
    
    return distances, shortest_paths

# def compute_shortest_paths_unweighted(matrix, odd_vertices):
#     """
#     Compute the shortest path lengths and actual paths between all pairs of odd-degree vertices.

#     Returns:
#         distances (dict): Shortest path lengths between odd vertices.
#         shortest_paths (dict): Actual shortest paths as lists of nodes.
#         all_shortest_paths (dict): All shortest paths as lists of nodes.
#     """
#     G = nx.from_pandas_adjacency(matrix)

#     distances = {}
#     shortest_paths = {}
#     all_shortest_paths = {}

#     for u in odd_vertices:
#         lengths, paths = nx.single_source_dijkstra(G, u)  # Get both distances and paths
#         for v in odd_vertices:
#             if u != v:
#                 distances[(u, v)] = lengths[v]
#                 shortest_paths[(u, v)] = paths[v]
                
#                 # Find all shortest paths between u and v
#                 all_paths = list(nx.all_shortest_paths(G, source=u, target=v, weight='weight'))
#                 all_shortest_paths[(u, v)] = all_paths

#     print("All Shortest Paths and Corresponding Distances:")
#     for (u, v), paths in all_shortest_paths.items():
#         print(f"{u} -> {v}: {distances[(u, v)]}, Paths: {paths}")

#     return distances, shortest_paths


def minimum_weight_matching_unweighted(odd_vertices, distances):
    """
    Finds the minimum weight perfect matching for odd-degree vertices in an unweighted graph.
    """
    G = nx.Graph()
    for (u, v), weight in distances.items():
        G.add_edge(u, v, weight=weight)
    
    # Compute minimum weight perfect matching
    matching = nx.algorithms.matching.min_weight_matching(G)
    return matching

# def add_duplicate_edges_unweighted(matrix, matching):
#     """
#     Adds duplicate edges to the adjacency matrix based on the matching.
#     """
#     for u, v in matching:
#         # Increment edge weight for both directions
#         matrix.at[u, v] += 1
#         matrix.at[v, u] += 1

def add_duplicate_edges_unweighted(matrix, matching, shortest_paths):
    """
    Duplicates the edges along the shortest paths for each matching pair
    instead of directly modifying the adjacency matrix.
    
    Parameters:
        matrix (pd.DataFrame): Adjacency matrix representing the graph.
        matching (list of tuples): List of vertex pairs in the matching.
        shortest_paths (dict): Dictionary containing shortest paths between all pairs of vertices.
    """
    for u, v in matching:
        if (u, v) not in shortest_paths and (v, u) not in shortest_paths:
            raise ValueError(f"No shortest path found for the pair ({u}, {v})")

        # Get the shortest path for the current pair
        path = shortest_paths.get((u, v), shortest_paths.get((v, u)))

        # Duplicate edges along the path
        for i in range(len(path) - 1):
            node1 = path[i]
            node2 = path[i + 1]
            matrix.at[node1, node2] += 1
            matrix.at[node2, node1] += 1

def dfs_eulerian_circuit(matrix, start_node='VSS'):
    """
    Finds an Eulerian circuit on the modified graph.
    """
    traversal_path = []

    def dfs(node):
        for neighbor in matrix.columns:
            while matrix.at[node, neighbor] > 0:  # Use a while loop to handle parallel edges
                matrix.at[node, neighbor] -= 1
                matrix.at[neighbor, node] -= 1
                dfs(neighbor)
        traversal_path.append(node)

    dfs(start_node)
    return traversal_path[::-1]

def solve_cpp_unweighted(connection_matrix, start_node='VSS'):
    """
    Solves the Chinese Postman Problem for an unweighted undirected graph.
    """
    # Check graph connectivity
    G = nx.from_pandas_adjacency(connection_matrix)
    if not nx.is_connected(G):
        raise ValueError("The graph is not connected.")
    
    connection_matrix_step4 = connection_matrix.copy()
    # Step 1: Find odd-degree vertices
    odd_vertices = find_odd_degree_vertices(connection_matrix)
    # if odd_vertices:
    #     print("Odd-degree vertices:", odd_vertices)

    # Step 2: Compute shortest paths for unweighted graph
    distances, shortest_paths = compute_shortest_paths_unweighted(connection_matrix, odd_vertices)

    # Step 3: Match odd-degree vertices
    matching = minimum_weight_matching_unweighted(odd_vertices, distances)

    # Step 4: Add duplicate edges to make the graph Eulerian
    add_duplicate_edges_unweighted(connection_matrix, matching, shortest_paths)

    # Step 5: Find Eulerian circuit
    if start_node not in connection_matrix.index:
        raise ValueError(f"Start node {start_node} is not in the adjacency matrix.")
    eulerian_circuit = dfs_eulerian_circuit(connection_matrix, start_node=start_node)

    return eulerian_circuit

def verify_traversal(matrix, traversal_path):
    """
    Verifies whether the traversal path exactly matches all edges in the undirected graph.
    Reports missing or extra edges if discrepancies are found.
    """
    # Extract original edges from the adjacency matrix
    original_edges = set()
    for node in matrix.index:
        for neighbor in matrix.columns:
            if matrix.at[node, neighbor] > 0:
                original_edges.add(frozenset([node, neighbor]))  # Use frozenset to represent undirected edges

    # Count edges in the traversal path
    traversed_edges = []
    for i in range(len(traversal_path) - 1):
        edge = frozenset([traversal_path[i], traversal_path[i + 1]])
        traversed_edges.append(edge)

    traversed_edges_set = set(traversed_edges)

    # Find missing and extra edges
    missing_edges = original_edges - traversed_edges_set
    extra_edges = traversed_edges_set - original_edges

    # Report discrepancies
    if missing_edges or extra_edges:
        print(f"Discrepancies found in traversal path:")
        if missing_edges:
            print(f"Missing edges: {missing_edges}")
        if extra_edges:
            print(f"Extra edges: {extra_edges}")
        return False

    # # Check if traversal path contains duplicates for edges in the graph
    # edge_counts = {edge: traversed_edges.count(edge) for edge in traversed_edges_set}
    # for edge in original_edges:
    #     if edge_counts.get(edge, 0) != matrix.at[list(edge)[0], list(edge)[1]]:
    #         print(f"Edge {edge} traversed {edge_counts.get(edge, 0)} times but expected {matrix.at[list(edge)[0], list(edge)[1]]}.")
    #         return False

    # print("Traversal path matches the original graph exactly.")
    return True

# Example for processing files
base_dirs = {
}

maxseqlength = float('-inf')

# Load ignore list
ignore_dirs = set()
with open("isomorphic_graphs.txt", "r") as f:
    for line in f:
        path_parts = line.strip().split('/')
        if len(path_parts) >= 2:
            ignore_dirs.add(f"{path_parts[0]}/{path_parts[1]}")

# Loop through each base directory
for base_dir, end in base_dirs.items():
    for i in range(1, end):
        number = str(i)
        dir_path = f"{base_dir}/{number}"
        # print(f"Processing directory: {dir_path}")
        
        if dir_path in ignore_dirs:
            continue

        connect_dir = f"{base_dir}/{number}/Graph{number}_compress6.csv"
        
        # try:
        connection_matrix = read_connection_matrix(connect_dir)
        connection_matrix_check = connection_matrix.copy()

        # Solve CPP
        traversal_result = solve_cpp_unweighted(connection_matrix, start_node='VSS')

        if not verify_traversal(connection_matrix_check, traversal_result):
            print(f"Traversal for {connect_dir} is incomplete: missing edges detected.")
        # else:
        #     print(f"Traversal for {connect_dir} successfully covers all edges.")

        if len(traversal_result) > maxseqlength:
            maxseqlength = len(traversal_result)

        # Convert traversal result to a padded NumPy array
        max_length = 1024
        # print(traversal_result)
        # padded_traversal_result = np.full(max_length, 'TRUNCATE', dtype='<U32')
        # padded_traversal_result[:len(traversal_result)] = traversal_result[:max_length]

        # Save the NumPy array
        save_dir = f"{base_dir}/{number}/Sequence{number}_chinese.npy"
        # np.save(save_dir, padded_traversal_result)
        np.save(save_dir, traversal_result)

        # except Exception as e:
        #     print(f"Error processing {base_dir}/{number}: {e}")

print('Max sequence length: ' + str(maxseqlength))
