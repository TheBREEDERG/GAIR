import sys
import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))
import numpy as np
from numpy.lib.stride_tricks import as_strided
import source.Utilities as Utilities


"""
Save the parameters, inliers and other usefull information of the retrieved superquadric.
"""
class Model:

    def __init__(self, param, notRefPar, inliers, idx, errValue, patchPoints, patchidx, time_best, list_num_inl, true_model = True):
        if true_model:
            self.valid = True
            self.parameters = param
            self.notRefPar = notRefPar
            self.inliers = inliers
            self.indexInliers = idx
            self.patchPoints = patchPoints
            self.patchidx = patchidx
            self.errValue = errValue #error values of inliers
            self.time_best = time_best # list of iteration when a new best model is found
            self.list_num_inl = list_num_inl # list of num_inl found at each iteration
        else:
            self.parameters = param
            self.valid = False




    def getNumInliers(self):
        return len(self.inliers)

    def getParameters(self):
        return self.parameters

    def getInliers(self):
        return self.inliers

    def getIndexInliers(self):
        return self.indexInliers

    def getErrValue(self):
        return self.errValue

    # TODO: spostare la creazione di superquadriche sul model, senza usare open3d
    def createSuperquadric(self, num = 10000, arclen = 0.3):
        return Utilities.create_superquadric_from_param(self.parameters, n= num, ac= arclen)
    
    """
    Compute the distance between the superquadric model and the pointcloud. Used when computing
    the Chamfer Distance.

    Parameters:
    pointsmodel (ndarray[m, 3]): points on the surface of the superquadric model.
    ori_pc (ndarray[n, 3]): input pointcloud
    th (float): threshold to ensure robustness to outlier

    Returns:
    min_dist (ndarray[m]): minimal distance from the pointcloud for each point of the model. 
    """
    def primitive_to_pointcloud(self, pointsmodel, ori_pc, th):
        # for each point in model, compute minimal distance with original pointcloud
        min_dist = np.zeros((pointsmodel.shape[0]))
        for i in range(pointsmodel.shape[0]):
            t = pointsmodel[i].copy()
            temp = as_strided(t, strides=(0,t.strides[0]), shape=ori_pc.shape)
            distance = ori_pc - temp  # dim of original_pc
            distance_vector = np.linalg.norm(distance, axis=1)  # norms distance for each point in model
            # this vector is ordered as the original pintcloud, we want the min distance not the index of the min point ;
            temp_dis =  np.min(distance_vector)
            #min_dist[i] = temp_dis

            # bounded with 1 - e^(-||x - m||_2)
            #min_dist[i] = 1 - np.exp(-temp_dis)
            
            # boundeed with threshold of Ransac as point-model distance
            #if temp_dis <= th:
            #    min_dist[i] = temp_dis
            #else:
            #    min_dist[i] = th * 5
            min_dist[i] = temp_dis
        
        
        return min_dist



if __name__ == "__main__":
    ori = np.ones((10,3))  # np.random.random((10,3))
    print(ori)
    print()
    t = np.array([1,0,1])
    temp = as_strided(t, strides=(0,t.strides[0]), shape=(10,3))
    print(temp)
    print(ori - temp)
    print(np.linalg.norm(ori - temp, axis=1))