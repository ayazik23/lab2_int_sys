clear; clc; close all;
rng(7);
% Main task: 1 input, 8 hidden neurons, 1 linear output.
X = linspace(0,1,20);
d = (1 + 0.6*sin(2*pi*X/0.7) + 0.3*sin(2*pi*X))/2;

% Initialize weights and biases.
H = 8;
W = randn(H, size(X,1));
b = randn(H,1);
V = 0.3*randn(1,H);
c = 0;
eta = 0.02;
maxEpochs = 100000;
loss = zeros(1,maxEpochs);

for epoch = 1:maxEpochs
    for i = 1:size(X,2)
        % Forward propagation
        a = tanh(W*X(:,i) + b);
        y = V*a + c;
        e = d(i) - y;

        % Backpropagation: compute both gradients before changing weights.
        deltaOutput = e;
        deltaHidden = (V' * deltaOutput) .* (1-a.^2);

        % Update parameters
        W = W + eta*deltaHidden*X(:,i)';
        b = b + eta*deltaHidden;
        V = V + eta*deltaOutput*a';
        c = c + eta*deltaOutput;
    end
    % Evaluate all training samples with the current weights.
    prediction = V*tanh(W*X + b) + c;
    loss(epoch) = mean((d-prediction).^2);
    if loss(epoch) <= 1e-4
        break;
    end
end
loss = loss(1:epoch);
fprintf('Epochs: %d\n', epoch);
fprintf('Training MSE: %.8f\n', loss(end));
disp('Hidden weights:'); disp(W);
disp('Hidden biases:'); disp(b);
disp('Output weights:'); disp(V);
disp('Output bias:'); disp(c);

% Evaluate the learned function between training points.
xTest = linspace(0,1,201);
dTest = (1 + 0.6*sin(2*pi*xTest/0.7) + 0.3*sin(2*pi*xTest))/2;
yTest = V*tanh(W*xTest + b) + c;
fprintf('Dense-grid MSE: %.8f\n', mean((dTest-yTest).^2));
figure;
plot(xTest,dTest,'b-',xTest,yTest,'r--',X,d,'ko'); grid on;
xlabel('x'); ylabel('y'); title('Function approximation');
legend('Target','MLP prediction','Training samples');

figure;
semilogy(1:epoch,loss); grid on;
xlabel('Epoch'); ylabel('MSE'); title('Training error');
