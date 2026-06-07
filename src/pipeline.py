if __name__ == "__main__":
    import os, sys
    sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
    __package__ = "HalluHunter.src"


from typing import Literal, Union

from algorithm.main import HalluHunter
from algorithm_mh.main import HalluHunterMH
import argparse

if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--mode", type=Literal["single-hop", "multi-hop"], default="single-hop", help="Mode of the pipeline, e.g. single-hop, multi-hop, etc.")
    parser.add_argument("--out_file_name", type=str, default="stem", help="Output file name")
    parser.add_argument("--topics_path", type=str, default="data/topics.json", help="Path to the topics file")
    parser.add_argument("--graph_dir", type=str, default="graph", help="Directory to save the graph file")
    parser.add_argument("--text_dir", type=str, default="text", help="Directory to save the text file")
    parser.add_argument("--neo4j_url", type=str, default="bolt://localhost:7687", help="URL of the Neo4j database")
    parser.add_argument("--neo4j_username", type=str, default="neo4j", help="Username for the Neo4j database")
    parser.add_argument("--neo4j_password", type=str, default="password", help="Password for the Neo4j database")
    parser.add_argument("--show_graph", action="store_true", help="Whether to show the graph")
    parser.add_argument("--embedding_training", action="store_true", help="Whether to train the embedding model")

    # optional arguments for waivingembedding training
    parser.add_argument("--text_path", type=str, default="data/text.txt", help="Path to the text file for training the embedding model")
    parser.add_argument("--topic_map_path", type=str, default="data/topic_map.json", help="Path to the topic map file")
    parser.add_argument("--embedding_model_path", type=str, default="embedding_model", help="Path to save the trained embedding model")
    parser.add_argument("--embedding_map_path", type=str, default="embedding_map.json", help="Path to save the embedding map")

    # extra optional arguments for multi-hop generation
    parser.add_argument("--graph_path", type=str, default="graph/graph.gpickle", help="Path to save the graph file")

    # generators for question generation
    parser.add_argument("--question_generate_flag", action="store_true", help="Whether to generate questions")
    parser.add_argument("--res_dir", type=str, default="result", help="Directory to save the generated questions")
    parser.add_argument("--question_dir", type=str, default="question", help="Directory to save the generated question files")
    parser.add_argument("--question_type", type=Literal["wh", "yes_no", "MC"], default="wh", help="Type of questions to generate, e.g. wh, yes_no, etc.")
    parser.add_argument("--number_of_questions_per_loop", type=int, default=1000, help="Number of questions to generate per loop")
    parser.add_argument("--limit_nodes", type=int, default=20000, help="Limit on the number of nodes to process for question generation")
    parser.add_argument("--check_grammar", action="store_true", help="Whether to check the grammar of the generated questions")
    parser.add_argument("--diversify_method", type=Union[Literal["GPT", "trans"], None], default=None, help="Method to diversify the generated questions, e.g. GPT, translation, etc.")

    # iterators
    parser.add_argument("--model", type=str, default="gpt-4o", help="Model to use for question generation, e.g. gpt-3.5-turbo, gpt-4, etc.")
    parser.add_argument("--provider", type=str, default="openai", help="Provider of the model, e.g. openai, azure, etc.")
    parser.add_argument("--temperature", type=float, default=0.7, help="Temperature for the model")

    parser.add_argument("--top_k", type=int, default=10, help="Top k nodes to consider for question generation")
    parser.add_argument("--number_of_loops", type=int, default=5, help="Number of loops to run the question generation process")
    parser.add_argument("--batch_size", type=int, default=50, help="Batch size for question generation")
    parser.add_argument("--explore_constant", type=float, default=0.2, help="Explore constant for the question generation process")
    parser.add_argument("--low_accuracy_constant", type=float, default=0.4, help="Low accuracy constant for the question generation process")
    parser.add_argument("--report_path", type=str, default="report.json", help="Path to save the performance report of each iteration")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility")

    # extra arguments for multi-hop generation
    parser.add_argument("--hops", type=int, default=5, help="Number of hops for multi-hop question generation")

    args = parser.parse_args()
    print(args)

    if args.mode == "single-hop":
        pipeline_runner = HalluHunterMH(args)
    else:
        pipeline_runner = HalluHunterMH(args)
    pipeline_runner.run()