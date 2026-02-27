#include <vector>
#include <cmath>
#include <unordered_map>
#include <algorithm>
#include "GCoptimization.h"

/* Code for build the graph follow lib Graph-Cut and exploit alpha-expansion algorithm
	to solve the GC problem*/

/*
	OUTLIER = 0, SOURCE NODE;
	INLIER = 1, SINK NODE.
  */

/* Class to build the energy graph of the function that has to be minimize:
        E = E1 + E2, where E1 data fidelity term and E2 energy interaction term. 
*/
class GC_MMA
{
private:
	
	int type;
public:
        // eenrgy of the graph
	float energy;
	// map of the neighborhood
	std::unordered_map<int, std::vector<int>> neighborhood;
	// number of nodes in the graph
	int n_points;
	int optimal_labeling;
	// index of the inliers, set to zero vector
	std::vector<int> inliers; 
	int error; //preatty sure that is deprecated

	GC_MMA(int n_p, std::unordered_map<int, std::vector<int>> neigh);
	~GC_MMA();
	double g_energy(double coherency_term, double res1, double res2, double energy1, double energy2, double th);
	void labelling_single_model(int edge_num_max, std::vector<float> residual, 
				float thershold, float lambda, int function_type);
	void normals_labelling_single_model(int edge_num_max, std::vector<float> residual, 
				float thershold, float lambda, std::unordered_map<int, std::vector<double>> normals_coherence);
	void set_type(int type_);
};

GC_MMA::GC_MMA(int n_p, std::unordered_map<int, std::vector<int>> neigh)
{
	n_points = n_p;
	neighborhood = neigh;
	inliers = std::vector<int>(n_points, 0); 
	error = 0;

}

GC_MMA::~GC_MMA()
{
}

void GC_MMA::set_type(int type_)
{
	type = type_;
}

// function to compute the energy for interaction's points with respect to the normal vectors of the points themself
double GC_MMA::g_energy(double coherency_term, double res1, double res2, double energy1, double energy2, double th)
{
	
	
	return coherency_term * ( 0.5 * (energy1 + energy2));
}


// core function to apply inlier refinement. Build the graph associate to data and to the energy function and minimize it by found a new set of inliers points.
void GC_MMA::normals_labelling_single_model(int edge_num_max, std::vector<float> residual, 
				float thershold, float lambda, std::unordered_map<int, std::vector<double>> normals_coherence)
{
	//int point_number;
	//size_t edge_num_max;


	// Initializing the problem graph for the graph-cut algorithm.
	Energy<double, double, double> *problem_graph =
				new Energy<double, double, double>(n_points, // The number of vertices
					edge_num_max, // The number of max edges
					NULL);  

	// Add a vertex for each point
	for (auto i = 0; i < n_points; ++i)
				problem_graph->add_node();


	// The distance and energy for each point
	float max = thershold; //*std::max_element(residual.begin(), residual.end());
	max = max * (9/4);
	std::vector<float> norm_residual(n_points, 0);
	float norm_thershold = thershold / max;
	std::vector<float> ones(n_points, 1);
	std::vector<float> powers(n_points, 0);
	std::vector<float> tmp_ene(n_points, 0);
	for(int pi = 0; pi < n_points; ++pi)
	{	
		if (residual[pi] < 0)
			residual[pi] = - residual[pi];

		norm_residual[pi] = residual[pi] / max;
	    norm_residual[pi] =  (norm_residual[pi] < 0.0) ? 0.0 : (1.0 < norm_residual[pi]) ? 1.0 : norm_residual[pi];

		//if (norm_residual[pi] >= 1.0)
		//	norm_residual[pi] = 1.0;
		powers[pi] = std::pow(norm_residual[pi], 2);
		tmp_ene[pi] = ones[pi] - powers[pi];
	}

	// Estimate the vertex capacities (Unary function energy)
	for(int i = 0; i < n_points; ++i)
	{
		if (residual[i] < thershold)
			//add edges from the point to the sink, as the sink represent inlier
			problem_graph->add_term1(i, lambda * tmp_ene[i], 0); 
		else
			//add edges from the source to the point as the source represent outlier
			problem_graph->add_term1(i, 0, lambda * (1 - tmp_ene[i]));
	}

	std::vector<std::vector<int>> seen_edges(n_points, std::vector<int>(n_points, 0)); // Initialize it at 0, matrix NxN

	if(lambda > 0) // Ferra model
	{
		// e10, e01 = NormalCoherency
		// e11 = 0
		// e00 = g(p,q,NormalCoherency)
		double energy1, energy2;
		double e00 = 0, e11 = 0;

		// Iterate through all points and set their edges
		for (int point_idx = 0; point_idx < n_points; ++point_idx)
		{
			energy1 = tmp_ene[point_idx];
			// Iterate through  all neighbors (Binary function energy)
			int count = 0;
			for (const int &actual_neighborhood : neighborhood[point_idx])
			{
				if (actual_neighborhood == point_idx)
				{
					printf("Non dovremme :(");
					continue;
				}
				if (seen_edges[actual_neighborhood][point_idx] == 1 || 
					seen_edges[point_idx][actual_neighborhood] == 1 )
					continue;

				seen_edges[actual_neighborhood][point_idx] = 1;
				seen_edges[point_idx][actual_neighborhood] = 1;

				double e10 = normals_coherence[point_idx][count];
				double e01 = e10;

				energy2 = tmp_ene[actual_neighborhood];
				
				e00 = g_energy(e10, residual[point_idx], residual[actual_neighborhood], energy1, energy2, thershold);
				//printf("%f \n", e00);
				//e00 = 1 - e00;
				//printf("e00 = %f \n", e00);
				if (e00 > 1.00000)
					printf("e00 out of bound %f \n", e00);

				if (e00 + e11 > e10 + e01)
					printf("Non sub cost metric");

				problem_graph->add_term2(point_idx, actual_neighborhood,
											 e00 * lambda, e10 * lambda, e01 * lambda, 0);
				if (problem_graph->error == 1)
				{
					error = 1;
					delete problem_graph;
					return;
				}
				count = count + 1;
			}
		}	
	}

	// Run the standard st-graph-cut algorithm
	 energy = problem_graph->minimize();
	 optimal_labeling = 1;

	for (int point_idx=0; point_idx < n_points; ++point_idx)
		if (problem_graph->what_segment(point_idx) == Graph<double, double, double>::SINK)
			inliers[point_idx] = 1;

	// Clean the memory
	delete problem_graph;
}



void GC_MMA::labelling_single_model(int edge_num_max, std::vector<float> residual, 
				float thershold, float lambda, int function_type){

//int point_number;
//size_t edge_num_max;


// Initializing the problem graph for the graph-cut algorithm.
Energy<double, double, double> *problem_graph =
			new Energy<double, double, double>(n_points, // The number of vertices
				edge_num_max, // The number of max edges
				NULL);  

// Add a vertex for each point
for (auto i = 0; i < n_points; ++i)
			problem_graph->add_node();


// The distance and energy for each point
float max = thershold; //*std::max_element(residual.begin(), residual.end());
max = max * (9/4);
std::vector<float> norm_residual(n_points, 0);
float norm_thershold = thershold / max;
std::vector<float> ones(n_points, 1);
std::vector<float> powers(n_points, 0);
std::vector<float> tmp_ene(n_points, 0);
for(int pi = 0; pi < n_points; ++pi)
{	
	if (residual[pi] < 0)
		residual[pi] = - residual[pi];

	norm_residual[pi] = residual[pi] / max;
    norm_residual[pi] =  (norm_residual[pi] < 0.0) ? 0.0 : (norm_residual[pi] > 1.0) ? 1.0 : norm_residual[pi];

	//if (norm_residual[pi] >= 1.0)
	//	norm_residual[pi] = 1.0;
	powers[pi] = std::pow(norm_residual[pi], 2);
	tmp_ene[pi] = ones[pi] - powers[pi];
}

// Estimate the vertex capacities (Unary function energy)
for(int i = 0; i < n_points; ++i)
{
	if (residual[i] < thershold)
		//add edges from the point to the sink, as the sink represent inlier
		problem_graph->add_term1(i, lambda * tmp_ene[i], 0); 
	else
		//add edges from the source to the point as the source represent outlier
		problem_graph->add_term1(i, 0, lambda * (1 - tmp_ene[i]));
}

std::vector<std::vector<int>> seen_edges(n_points, std::vector<int>(n_points, 0)); // Initialize it at 0, matrix NxN

if(lambda > 0 && function_type == -1) // potts
{	/*Another example, Potts model (also use WFcbMwGC):
		e00, e11 = 0
		e10, e01 = 1
	*/
	double e00 = 0, e11 = 0;
	double e10 = 1, e01 = 1;
	// Iterate through all points and set their edges
	for (int point_idx = 0; point_idx < n_points; ++point_idx)
	{
		// Iterate through  all neighbors (Binary function energy)
		//std::vector<int> actual_neighborhood = neight[point_idx]

		for (const int actual_neighborhood : neighborhood[point_idx])
		{
			if (actual_neighborhood == point_idx)
			{
				printf("Non dovremme :(");
				continue;
			}
			if (seen_edges[actual_neighborhood][point_idx] == 1 || 
				seen_edges[point_idx][actual_neighborhood] == 1 )
				continue;
			
			seen_edges[actual_neighborhood][point_idx] = 1;
			seen_edges[point_idx][actual_neighborhood] = 1;
			
			
			if (e00 + e11 > 2.0)
				printf("Non sub cost metric");

			problem_graph->add_term2(point_idx, actual_neighborhood,
										e00 * lambda, e01 * lambda, e10 * lambda, e11 * lambda);


		}
	}		
}

if (lambda > 0 && function_type == 0) // gc-ransac
{
	// for esample the GC-RANSAC binary function work as:
	// from What Functions can be Minimazed with Graph Cut	
	// e10, e01 = 1
	// e11 = 0
	// e00 = 1 - (f(0,p)-f(0,q))/2 
	double energy1, energy2;
	double e00, e11 = 0;

	// Iterate through all points and set their edges
	for (int point_idx = 0; point_idx < n_points; ++point_idx)
	{
		energy1 = tmp_ene[point_idx];
		// Iterate through  all neighbors (Binary function energy)
		for (const int &actual_neighborhood : neighborhood[point_idx])
		{
			if (actual_neighborhood == point_idx)
			{
				printf("Non dovremme :(");
				continue;
			}
			if (seen_edges[actual_neighborhood][point_idx] == 1 || 
				seen_edges[point_idx][actual_neighborhood] == 1 )
				continue;
			
			seen_edges[actual_neighborhood][point_idx] = 1;
			seen_edges[point_idx][actual_neighborhood] = 1;

			energy2 = tmp_ene[actual_neighborhood];
			//e00 = 1 - (0.5 * (energy1 + energy2));
			e00 = (0.5 * (energy1 + energy2));
			

			
			if (e00 > 1.0){printf("diocane");}

			if (e00 + e11 > 2.0)
				printf("Non sub cost metric");

			problem_graph->add_term2(point_idx, actual_neighborhood,
										e00 * lambda, lambda, lambda, 0);
		}
	}		
}



	

// Run the standard st-graph-cut algorithm
 energy = problem_graph->minimize();
 optimal_labeling = 1;

for (int point_idx=0; point_idx < n_points; ++point_idx)
	if (problem_graph->what_segment(point_idx) == Graph<double, double, double>::SINK)
		inliers[point_idx] = 1;

// Clean the memory
delete problem_graph;



}
