#include <iostream>
#include <vector>
#include <random>
//#include <nlohmann/json.hpp>

using namespace std;

vector<double> X = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10};
vector<double> Y_true;
vector<double> Y_pred;



void createLinearRelation(const vector<double>& X,vector<double>& Y);
double generateRandomNumber();
void predictValues(const vector<double>& X, const double a, const double b, vector<double> &predictedValues);
double calculateLossFunction(const vector<double>& Y_true, const vector<double>& Y_pred);
pair<double, double> gradientDescent(const vector <double> & X, const vector<double> & Y_true, const vector <double>  & Y_pred, double a, double b, double learningRate);
// numbers
void Rsquared(const vector <double> & Y_true, const vector <double> & Y_pred, const vector <double> & X);
    //SSres

int main(){
    
    double a = 0.5;
    double b = 0.5;
    double LearningRate = 0.001;
    int index = 0;

    createLinearRelation(X, Y_true);

    while(index < 10000){
    predictValues(X, a, b, Y_pred);
    double mse = calculateLossFunction(Y_true, Y_pred);
    auto result = gradientDescent(X, Y_true, Y_pred, a, b, LearningRate);
    a = result.first;
    b = result.second;

    cout << "This is te following " << mse << "I\n";
    cout << "A " << a << " B " << b;
    index ++;
    }





    return 0;
}
// updates the y_values with linear relation from x
void createLinearRelation(const vector<double>& X, vector <double>& Y){
    Y.clear();
    for(double x : X) Y.push_back(2* x + 1 );
}
double generateRandomNumber(){
    random_device rd;
    mt19937 gen(rd());
    uniform_real_distribution <>dis(0.0, 1);
    return dis(gen);
}

void predictValues(const vector<double> & X, const double a, const double b, vector<double> & Y){
    Y.clear();
    for (double x : X) Y.push_back(a* x + b);
    }
    
double calculateLossFunction(const vector<double> & Y_true, const vector<double> & Y_pred){
    double sum = 0.0;
    for (int i =0; i <  Y_true.size(); i++) {
        double diff = Y_true[i] - Y_pred[i];
        sum += pow(diff, 2);
    }
    return sum/Y_true.size();


}
std::pair<double, double> gradientDescent(const vector <double> & X, const vector<double> & Y_true, const vector <double>  & Y_pred, double a, double b, double learningRate){
    double sum = 0.0;
    // derivation of slope (a)
    for(int i=0; i < X.size(); i++){
        double diff = X[i] * (Y_true[i]-Y_pred[i]);
        sum += diff;
    }
    double derivate_a = -(2.0/X.size()) * sum;
    double new_a = a - learningRate * derivate_a;
    sum = 0.0;
    // derivation of intercept (b)
    for (int i=0; i < X.size(); i++ ){
        double diff = Y_true[i] - Y_pred[i];
        sum += diff;
    }
    double derivate_b = -(2.0/X.size()) * sum;
    double new_b = b - learningRate* derivate_b;

    return {new_a, new_b};
}
void Rsquared(const vector <double> & Y_true, const vector <double> & Y_pred, const vector <double> & X){
    double R_squared;
    double SSres;
    double SStot;
    //SS res
    double sum = 0.0;
    for (int i=0; i < X.size(); i++){
        double diff = Y_true[i] - Y_pred[i];
        sum = pow(diff, 2);
    }
    SSres = sum;
    // mean 
    sum = 0.0;
    for(int i=0; i<X.size(); i++){
        sum +=Y_true[i];
    }

    //SS tot
    double mean = sum/ Y_true.size();
    sum = 0.0;
    for (int i=0; i < X.size(); i++){
        double diff = Y_true[i] - mean;
        sum += pow(diff, 2);

    }
    SStot = sum;
    R_squared = 1 - (SSres/SStot); 
    cout << "R Squated:" << R_squared << "I\n";
}
