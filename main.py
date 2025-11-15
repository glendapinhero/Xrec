import pandas as pd
import networkx as nx
import os
import random
from pyvis.network import Network
import webbrowser
from collections import Counter
from bertopic import BERTopic
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
import hypernetx as hnx
import json
from sklearn.model_selection import train_test_split
import numpy as np


# -------------------------------------------------------------------------- #
# --- Phase 1: Enriched Knowledge Graph Creation (Neutrosophic Edges) --- #
# -------------------------------------------------------------------------- #

def create_enriched_knowledge_graph(df):
    """
    Builds a knowledge graph with Neutrosophic edge weights from course data.
    """
    G = nx.Graph()
    print(f"\nBuilding graph from training data ({len(df)} interactions)...")
    df['short_description'] = df['short_description'].fillna('')

    print("Phase 1: Discovering topics with a Tuned BERTopic Model...")
    unique_courses_df = df.drop_duplicates(subset=['course_id']).reset_index(drop=True)
    unique_descriptions = unique_courses_df['short_description'].tolist()

    vectorizer_model = TfidfVectorizer(stop_words="english", min_df=2)

    # NEW ADJUSTMENT 1: Further increase n_clusters for KMeans for more distinct topics
    cluster_model = KMeans(n_clusters=40, random_state=42, n_init=10)  # Changed from 30 to 40

    topic_model = BERTopic(language="english", calculate_probabilities=False, hdbscan_model=cluster_model,
                           verbose=False,
                           vectorizer_model=vectorizer_model)
    discovered_topics, _ = topic_model.fit_transform(unique_descriptions)

    print("Phase 2: Assigning discovered topics...")
    course_info = {}
    course_id_to_topic_id = {str(row['course_id']): discovered_topics[index] for index, row in
                             unique_courses_df.iterrows()}
    for index, row in unique_courses_df.iterrows():
        course_id = str(row['course_id'])
        topic_id = course_id_to_topic_id.get(course_id, -1)
        topic_keywords = topic_model.get_topic(topic_id) if topic_id != -1 else []

        # NEW ADJUSTMENT 2: Increase number of topic tags used for course info
        course_info[course_id] = {'description': row['short_description'], 'topic_id': topic_id,
                                  'tags': [w for w, s in
                                           topic_keywords[
                                           :10]] if topic_keywords else []}  # Changed from 7 to 10 for richer tags

    print("Phase 3: Inferring learner personas...")
    learner_personas = {}
    all_learner_topic_counts = Counter()  # To calculate IDF for learner personas

    # First pass to collect all topic counts for IDF
    for learner_id in df['learner_id'].astype(str).unique():
        learner_interactions = df[df['learner_id'].astype(str) == learner_id]
        for _, interaction_row in learner_interactions.iterrows():
            course_id = str(interaction_row['course_id'])
            topic_id = course_info.get(course_id, {}).get('topic_id', -1)
            if topic_id != -1:
                all_learner_topic_counts[topic_id] += 1

    num_learners = len(df['learner_id'].astype(str).unique())

    for learner_id in df['learner_id'].astype(str).unique():
        learner_interactions = df[df['learner_id'].astype(str) == learner_id]
        learner_topic_frequency = Counter()
        for _, interaction_row in learner_interactions.iterrows():
            course_id = str(interaction_row['course_id'])
            rating = interaction_row['learner_rating']
            topic_id = course_info.get(course_id, {}).get('topic_id', -1)
            if topic_id != -1:
                # Weight topic frequency by rating to capture positive interest
                learner_topic_frequency[topic_id] += rating

        # NEW ADJUSTMENT 3: Use TF-IDF like weighting for learner personas
        # This helps identify distinctive topics for a learner
        weighted_persona_topics = {}
        for topic_id, tf in learner_topic_frequency.items():
            idf = np.log(num_learners / (1 + all_learner_topic_counts[topic_id]))  # +1 smoothing
            weighted_persona_topics[topic_id] = tf * idf

        # Sort by weighted score to get the most distinctive topics
        if weighted_persona_topics:
            # Increased number of topics for persona
            learner_personas[learner_id] = [topic for topic, score in
                                            sorted(weighted_persona_topics.items(), key=lambda item: item[1],
                                                   reverse=True)[:7]]  # Changed from 5 to 7 topics
        else:
            learner_personas[learner_id] = []

    print("Phase 4: Building graph with Neutrosophic edges...")
    for index, row in df.iterrows():
        learner_id, course_id, rating = str(row['learner_id']), str(row['course_id']), row['learner_rating']
        # Persona now contains topic_ids, not tags directly
        persona_topic_ids = learner_personas.get(learner_id, [])
        course_topic_id = course_info.get(course_id, {}).get('topic_id', -1)

        learner_node_id, course_node_id = f"L_{learner_id}", f"C_{course_id}"

        # Get topic keywords for display in learner persona
        learner_persona_display_tags = []
        for topic_id in persona_topic_ids:
            topic_keywords = topic_model.get_topic(topic_id) if topic_id != -1 else []
            if topic_keywords:
                learner_persona_display_tags.extend(
                    [w for w, s in topic_keywords[:3]])  # Take top 3 keywords per persona topic

        G.add_node(learner_node_id, label='Learner', original_id=learner_id,
                   persona=', '.join(
                       list(set(learner_persona_display_tags))))  # Use set to avoid duplicate display tags
        G.add_node(course_node_id, label='Course', original_id=course_id,
                   description=course_info.get(course_id, {}).get('description', ''),
                   tags=', '.join(course_info.get(course_id, {}).get('tags', [])),
                   topic_id=course_topic_id)  # Store topic_id for later use

        # Match score now based on matching topic IDs in persona
        match_score = 0
        if persona_topic_ids and course_topic_id != -1:
            if course_topic_id in persona_topic_ids:
                match_score = 1.0  # Direct match with a learner's persona topic
            else:
                # Can extend this to check for semantic similarity between topics if needed,
                # but for now, direct match is a strong signal.
                match_score = 0.2  # Small base score for non-direct match to allow exploration

        T, F, I = (rating - 1) / 4.0, (5 - rating) / 4.0, 1.0 - match_score

        scaled_rating = (rating - 1) / 4.0

        # NEW ADJUSTMENT 4: Re-calibrate pagerank_weight to strongly prioritize explicit rating and match score
        pagerank_weight = (scaled_rating * 0.7) + (match_score * 0.3)  # Increased match_score contribution
        pagerank_weight = max(0.01, pagerank_weight)

        G.add_edge(learner_node_id, course_node_id, rating=rating, match_score=match_score, T=T, I=I, F=F,
                   pagerank_weight=pagerank_weight)

    print("Phase 5: Detecting communities...")
    try:
        # NEW ADJUSTMENT 5: Increased resolution for community detection for potentially more granular communities
        communities = nx.community.louvain_communities(G, seed=123, resolution=1.2)
        for i, community_nodes in enumerate(communities):
            for node in community_nodes:
                if node in G.nodes:
                    G.nodes[node]['community'] = i
        print(f"Detected {len(communities)} communities.")
    except Exception as e:
        print(f"Community detection failed: {e}. Skipping community info.")

    print(
        f"--- Enriched Knowledge Graph creation complete! (Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}) ---")
    return G, course_info, topic_model, learner_personas  # Return topic_model and learner_personas for later use


# -------------------------------------------------------------------------- #
# --- Phase 2: Visualization of the Knowledge Graph (Pyvis) --- #
# -------------------------------------------------------------------------- #

def get_community_driven_sample(graph, num_communities=5, samples_per_community=20):
    if not graph or graph.number_of_nodes() == 0: return None
    print("\nCreating a diverse, community-driven sample for visualization...")
    communities = {}
    for node, data in graph.nodes(data=True):
        comm_id = data.get('community')
        if comm_id is not None:
            if comm_id not in communities: communities[comm_id] = []
            communities[comm_id].append(node)

    if not communities:
        sample_size = min(graph.number_of_nodes(), 150)
        return graph.subgraph(random.sample(list(graph.nodes()), k=sample_size))

    sorted_communities = sorted(communities.values(), key=len, reverse=True)
    final_sample_nodes = set()
    for community in sorted_communities[:num_communities]:
        if not community: continue

        # Prefer learners and courses in the community
        community_learners = [n for n in community if n.startswith('L_')]
        community_courses = [n for n in community if n.startswith('C_')]

        # Try to start with a learner, then a course, then any
        start_node = None
        if community_learners:
            start_node = random.choice(community_learners)
        elif community_courses:
            start_node = random.choice(community_courses)
        else:
            start_node = random.choice(community) if community else None

        if not start_node: continue

        bfs_nodes = {start_node}
        queue = [start_node]
        head = 0
        while head < len(queue) and len(bfs_nodes) < samples_per_community:
            curr = queue[head]
            head += 1
            for neighbor in nx.all_neighbors(graph, curr):
                if neighbor not in bfs_nodes:
                    bfs_nodes.add(neighbor)
                    queue.append(neighbor)
                    if len(bfs_nodes) >= samples_per_community: break
        final_sample_nodes.update(bfs_nodes)

    print(f"Sampled {len(final_sample_nodes)} nodes from top {num_communities} communities.")
    return graph.subgraph(final_sample_nodes)


def visualize_enriched_graph(graph_to_viz, output_filename):
    if not graph_to_viz or graph_to_viz.number_of_nodes() == 0: return
    print("Generating interactive Knowledge Graph visualization...")
    net = Network(height="800px", width="100%", notebook=False, directed=False, bgcolor="#222222", font_color="white",
                  cdn_resources='remote')

    for node_id, data in graph_to_viz.nodes(data=True):
        size = 15 + graph_to_viz.degree(node_id) * 2
        display_id = data.get('original_id', node_id.split('_')[-1])
        community_id = data.get('community', 'N/A')

        if data.get('label') == 'Learner':
            title = f"Learner: {display_id}\nPersona: {data.get('persona', 'N/A')}\nCommunity: {community_id}"
            net.add_node(node_id, label=f"L:{display_id}", title=title, color='lightblue', size=size,
                         group=community_id)
        else:
            title = f"Course: {display_id}\nTags: {data.get('tags', 'N/A')}\nCommunity: {community_id}"
            net.add_node(node_id, label=f"C:{display_id}", title=title, color='lightgreen', size=size,
                         group=community_id)

    for source, target, data in graph_to_viz.edges(data=True):
        rating, match_score = data.get('rating', 3), data.get('match_score', 0.5)
        color = '#00ff00' if rating >= 4 else '#ff0000' if rating < 3 else '#808080'
        title = f"Rating: {rating}\nMatch: {match_score:.2f}\nTIF: ({data.get('T', 0):.2f}, {data.get('I', 0):.2f}, {data.get('F', 0):.2f})"
        net.add_edge(source, target, title=title, color=color, width=4 if match_score >= 0.4 else 1.5,
                     dashes=match_score < 0.4)

    net.set_options('{"physics": {"barnesHut": {"gravitationalConstant": -3000}}}')
    try:
        # output_filename is already passed and is correct, no need to redefine
        net.write_html(output_filename)
        print(f"Successfully created interactive Knowledge Graph! Saved as '{output_filename}'")
        webbrowser.open(f"file:///{os.path.abspath(output_filename)}")
    except Exception as e:
        print(f"An error occurred while handling the KG visualization: {e}")


# ---------------------------------------------------------------------------------- #
# --- Phase 3: Hypergraph Creation, Sampling, and Visualization --- #
# ---------------------------------------------------------------------------------- #

def build_and_visualize_hypergraph_sample(course_info, df_raw, file_basename, num_top_topics=7,
                                          max_members_per_topic=20):
    print("\nBuilding full hypergraph...")
    hyperedge_dict = {}
    for course_id, info in course_info.items():
        topic_id = info.get('topic_id', -1)
        if topic_id != -1:
            hyperedge_id = f"Topic_{topic_id}"
            if hyperedge_id not in hyperedge_dict: hyperedge_dict[hyperedge_id] = set()
            hyperedge_dict[hyperedge_id].add(f"C_{course_id}")

    for _, row in df_raw.iterrows():
        learner_id, course_id = str(row['learner_id']), str(row['course_id'])
        topic_id = course_info.get(course_id, {}).get('topic_id', -1)
        if topic_id != -1:
            hyperedge_id = f"Topic_{topic_id}"
            if hyperedge_id in hyperedge_dict: hyperedge_dict[hyperedge_id].add(f"L_{learner_id}")

    cleaned_hyperedges = {tid: list(nodes) for tid, nodes in hyperedge_dict.items() if len(nodes) > 1}
    if not cleaned_hyperedges:
        print("No valid hyperedges found. Skipping hypergraph visualization.")
        return

    full_hypergraph = hnx.Hypergraph(cleaned_hyperedges)
    print(
        f"Full hypergraph created with {len(list(full_hypergraph.edges()))} topics and {len(list(full_hypergraph.nodes()))} members.")

    print(
        f"Creating a sample from the top {num_top_topics} largest topics, with max {max_members_per_topic} members per topic...")
    topic_sizes = {uid: len(nodes) for uid, nodes in full_hypergraph.incidence_dict.items()}
    sorted_topics = sorted(topic_sizes.items(), key=lambda item: item[1], reverse=True)
    top_topic_uids = [topic_uid for topic_uid, size in sorted_topics[:num_top_topics]]

    if not top_topic_uids:
        print("Could not identify top topics for sampling.")
        return

    sampled_hyperedge_dict = {}
    for topic_uid in top_topic_uids:
        if topic_uid in full_hypergraph.incidence_dict:
            all_members = list(full_hypergraph.incidence_dict[topic_uid])
            if len(all_members) > max_members_per_topic:
                sampled_members = random.sample(all_members, max_members_per_topic)
            else:
                sampled_members = all_members
            sampled_hyperedge_dict[topic_uid] = sampled_members

    hypergraph_sample = hnx.Hypergraph(sampled_hyperedge_dict)
    print(
        f"Sample created with {len(list(hypergraph_sample.edges()))} topics and {len(list(hypergraph_sample.nodes()))} unique members.")

    if not hypergraph_sample or len(list(hypergraph_sample.nodes())) == 0:
        print("Hypergraph sample is empty. Skipping visualization.")
        return

    print("\nGenerating interactive force-directed hypergraph visualization...")
    B = nx.Graph()
    for node_id in hypergraph_sample.nodes(): B.add_node(node_id, type='entity')
    for edge_id, members in hypergraph_sample.incidence_dict.items():
        B.add_node(edge_id, type='topic')
        for member_node_id in members:
            if member_node_id in B: B.add_edge(member_node_id, edge_id)

    net = Network(height="900px", width="100%", notebook=False, directed=False, bgcolor="#222222", font_color="white",
                  cdn_resources='remote')
    net.from_nx(B)

    for node in net.nodes:
        node_id = node['id']
        node_type = B.nodes[node_id]['type']
        if node_type == 'topic':
            num_members = len(hypergraph_sample.incidence_dict[node_id])
            node.update(color='#ffc400', size=20 + num_members * 1.5, shape='star', mass=5,
                        title=f"Topic: {node_id}\nMembers: {num_members}", label=node_id.replace('Topic_', 'T:'))
        else:
            label_prefix, entity_id = node_id.split('_')
            node.update(size=12, title=f"{'Learner' if label_prefix == 'L' else 'Course'} ID: {entity_id}",
                        label=f"{label_prefix}:{entity_id}", color='lightblue' if label_prefix == 'L' else 'lightgreen')

    for edge in net.edges: edge['color'] = 'rgba(200, 200, 200, 0.3)'
    physics_options = {
        "physics": {"barnesHut": {"gravitationalConstant": -5000, "centralGravity": 0.1, "springLength": 150}}}
    net.set_options(json.dumps(physics_options))

    try:
        output_filename = f"{file_basename}_hypergraph_TOP_TOPICS_Viz.html"
        net.write_html(output_filename)
        print(f"Successfully created interactive hypergraph! Saved as '{output_filename}'")
        webbrowser.open(f"file:///{os.path.abspath(output_filename)}")
    except Exception as e:
        print(f"An error occurred while creating the hypergraph visualization: {e}")


# ---------------------------------------------------------------------------------- #
# --- Phase 4: Recommendation Engine and Evaluation --- #
# ---------------------------------------------------------------------------------- #

def get_recommendations_weighted(graph, learner_id, courses_taken_ids, k=10,
                                 train_df_for_personalization=None,
                                 learner_personas=None):  # Added learner_personas
    """
    Generates top-k course recommendations using WEIGHTED Personalized PageRank.
    Optimized for better relevance by incorporating past positive interactions and
    learner persona into personalization.
    """
    learner_node_id = f"L_{learner_id}"
    if learner_node_id not in graph or graph.number_of_nodes() == 0:
        return []

    personalization = {node: 1e-8 for node in graph.nodes()}  # Base personalization for all nodes

    # NEW ADJUSTMENT 6: Dynamic personalization based on learner persona and past positive interactions
    learner_topic_persona = learner_personas.get(learner_id, [])
    if learner_topic_persona:
        # Give a stronger boost to the learner node itself
        personalization[learner_node_id] += 1.0  # Stronger initial boost

        # Distribute personalization across courses whose topics match the learner's persona
        # and positively rated courses
        relevant_nodes = set()
        for topic_id in learner_topic_persona:
            for node, data in graph.nodes(data=True):
                if data.get('label') == 'Course' and data.get('topic_id') == topic_id:
                    relevant_nodes.add(node)

        # Add positively rated courses to relevant_nodes
        if train_df_for_personalization is not None:
            learner_positive_interactions = train_df_for_personalization[
                (train_df_for_personalization['learner_id'].astype(str) == learner_id) &
                (train_df_for_personalization['learner_rating'] >= 4.0)
                ]['course_id'].tolist()
            for course_id in learner_positive_interactions:
                relevant_nodes.add(f"C_{course_id}")

        if relevant_nodes:
            # Distribute a portion of personalization to relevant courses
            personalization_per_relevant_node = 0.8 / len(relevant_nodes)  # Increased weight
            for node in relevant_nodes:
                if node in personalization:
                    personalization[node] += personalization_per_relevant_node
    else:
        # Fallback if no specific persona is found, still boost learner and positive interactions
        personalization[learner_node_id] += 0.5
        if train_df_for_personalization is not None:
            learner_positive_interactions = train_df_for_personalization[
                (train_df_for_personalization['learner_id'].astype(str) == learner_id) &
                (train_df_for_personalization['learner_rating'] >= 4.0)
                ]['course_id'].tolist()
            if learner_positive_interactions:
                personalization_per_course = 0.5 / len(learner_positive_interactions)
                for course_id in learner_positive_interactions:
                    course_node_id = f"C_{course_id}"
                    if course_node_id in personalization:
                        personalization[course_node_id] += personalization_per_course

    total_personalization = sum(personalization.values())
    if total_personalization > 0:
        personalization = {node: score / total_personalization for node, score in personalization.items()}
    else:
        # This case should be rare with base personalization
        print(
            f"Warning: Personalization vector for learner {learner_id} sums to zero. Returning empty recommendations.")
        return []

    for u, v, d in graph.edges(data=True):
        if 'pagerank_weight' not in d:
            d['pagerank_weight'] = 0.01

    pagerank_scores = nx.pagerank(graph, alpha=0.85, personalization=personalization, weight='pagerank_weight')

    course_scores = {
        node_id: score
        for node_id, score in pagerank_scores.items()
        if node_id.startswith('C_') and graph.nodes[node_id]['original_id'] not in courses_taken_ids
    }

    sorted_course_scores = sorted(course_scores.items(), key=lambda item: item[1], reverse=True)

    # NEW ADJUSTMENT 7: Community-aware re-ranking
    # Get learner's community
    learner_community = graph.nodes[learner_node_id].get('community')

    final_recommendations_node_ids = []
    community_recs = []
    other_recs = []

    # Separate recommendations into community-aligned and others
    for node_id, score in sorted_course_scores:
        course_community = graph.nodes[node_id].get('community')
        if learner_community is not None and course_community == learner_community:
            community_recs.append(node_id)
        else:
            other_recs.append(node_id)

    # Prioritize community recommendations
    final_recommendations_node_ids.extend(community_recs)
    final_recommendations_node_ids.extend(other_recs)  # Add non-community recommendations after

    # Take the top k unique original course IDs
    unique_recommendations = []
    seen_course_ids = set()
    for node_id in final_recommendations_node_ids:
        original_course_id = graph.nodes[node_id]['original_id']
        if original_course_id not in seen_course_ids and original_course_id not in courses_taken_ids:
            unique_recommendations.append(original_course_id)
            seen_course_ids.add(original_course_id)
        if len(unique_recommendations) >= k:
            break

    return unique_recommendations


def evaluate_recommender(graph, train_df, test_df, k=10, learner_personas=None):  # Added learner_personas
    """
    Calculates Precision@k and Recall@k for the recommender system.
    """
    print(f"\n--- Starting Evaluation (Top-{k} Recommendations) ---")

    test_df['course_id'] = test_df['course_id'].astype(str)
    ground_truth = test_df[test_df['learner_rating'] >= 4.0].groupby('learner_id')['course_id'].apply(set).to_dict()

    train_df['course_id'] = train_df['course_id'].astype(str)
    courses_taken = train_df.groupby('learner_id')['course_id'].apply(set).to_dict()

    precisions = []
    recalls = []

    learners_to_evaluate = list(ground_truth.keys())
    if not learners_to_evaluate:
        print("No learners in the test set with high ratings (>= 4.0) to evaluate.")
        return 0.0, 0.0

    total_learners = len(learners_to_evaluate)
    print(f"Evaluating on {total_learners} learners from the test set...")

    for i, learner_id in enumerate(learners_to_evaluate):
        print(f"\r  Processing learner {i + 1}/{total_learners}...", end="")

        true_positives = ground_truth.get(learner_id, set())
        if not true_positives:
            continue

        taken_courses = courses_taken.get(learner_id, set())

        # Passed learner_personas to the recommendation function
        recommendations = get_recommendations_weighted(graph, str(learner_id), taken_courses, k=k,
                                                       train_df_for_personalization=train_df,
                                                       learner_personas=learner_personas)

        hits = len(set(recommendations).intersection(true_positives))

        precision = hits / k if k > 0 else 0.0
        recall = hits / len(true_positives) if len(true_positives) > 0 else 0.0

        precisions.append(precision)
        recalls.append(recall)

    print("\n--- Evaluation Complete ---")
    avg_precision = sum(precisions) / len(precisions) if precisions else 0.0
    avg_recall = sum(recalls) / len(recalls) if recalls else 0.0

    print(f"Average Precision@{k}: {avg_precision:.4f}")
    print(f"Average Recall@{k}:    {avg_recall:.4f}")

    return avg_precision, avg_recall


# -------------------------------------------------------------------------- #
# --- Main Execution Block --- #
# -------------------------------------------------------------------------- #

if __name__ == "__main__":
    data_directory = 'data/'
    try:
        available_files = [f for f in os.listdir(data_directory) if f.endswith('.csv')]
        if not available_files:
            print(f"Error: No CSV files found in '{data_directory}'.")
            exit()
        print("Available CSV files:\n- " + "\n- ".join(available_files))
    except FileNotFoundError:
        print(f"Error: Directory '{data_directory}' not found.")
        exit()

    chosen_file = None
    while not chosen_file:
        user_input = input("\nPlease type the name of the file to process: ")
        if user_input in available_files:
            chosen_file = user_input
        else:
            print(f"Error: '{user_input}' is not a valid file.")

    full_file_path = os.path.join(data_directory, chosen_file)
    file_basename = chosen_file.split('.')[0]

    print("\nLoading data...")
    full_df = pd.read_csv(full_file_path)

    full_df['learner_id'] = full_df['learner_id'].astype(str)
    full_df['course_id'] = full_df['course_id'].astype(str)
    print(f"Original dataset has {len(full_df)} interactions.")

    interaction_counts = full_df['learner_id'].value_counts()
    # Ensure at least 2 interactions for both train and test for leave-one-out
    learners_to_keep = interaction_counts[interaction_counts >= 2].index
    filtered_df = full_df[full_df['learner_id'].isin(learners_to_keep)]
    print(f"Filtered out single-interaction learners. Kept {len(filtered_df)} interactions.")

    print("Splitting data using a leave-one-out strategy...")
    if filtered_df.empty:
        print("Error: No learners with 2 or more interactions found. Cannot proceed.")
        exit()

    test_df = filtered_df.groupby('learner_id').tail(1)
    train_df = filtered_df.drop(test_df.index)

    print(f"Training set size: {len(train_df)} interactions")
    print(f"Testing set size:  {len(test_df)} interactions")
    print(f"Unique learners in training set: {train_df['learner_id'].nunique()}")
    print(f"Unique learners in testing set:  {test_df['learner_id'].nunique()}")

    # Call create_enriched_knowledge_graph and get all returned values
    enriched_kg, course_info, topic_model_instance, learner_personas_dict = create_enriched_knowledge_graph(train_df)

    if enriched_kg and enriched_kg.number_of_nodes() > 0:
        kg_sample = get_community_driven_sample(enriched_kg, num_communities=5, samples_per_community=30)
        if kg_sample and kg_sample.number_of_nodes() > 0:
            output_kg_viz = f"{file_basename}_enriched_sample_KG.html"
            visualize_enriched_graph(kg_sample, output_kg_viz)
        else:
            print("Could not generate a sample for Knowledge Graph visualization.")
    else:
        print("Failed to create the Knowledge Graph. Exiting.")
        exit()

    build_and_visualize_hypergraph_sample(course_info, train_df, file_basename, num_top_topics=7,
                                          max_members_per_topic=20)

    # Pass the learner_personas_dict to the evaluation function
    evaluate_recommender(enriched_kg, train_df, test_df, k=10, learner_personas=learner_personas_dict)

    print("\n--- All processing and visualizations complete! ---")