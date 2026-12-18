clear
clc
close all

l=.25;
g=9.81;
m=1.959;
ix=0.089;
iy=0.144;
iz=.162;
A=zeros(12,12);
A(1,2)=1;A(3,4)=1;A(5,6)=1;A(7,8)=1;A(9,10)=1;A(11,12)=1;A(8,3)=g;A(10,1)=-g;
B=zeros(12,4);
B(2,2)=1/ix;B(4,3)=1/iy;B(6,4)=1/iz;B(12,1)=1/m;
C = eye(12);
D = zeros(1,1);

Step_time = 0.1;
Continious_system = ss(A,B,C,D);
Discrete_system = c2d(Continious_system,Step_time);
A_discrete = Discrete_system.A;
B_discrete = Discrete_system.B;
C_discrete = Discrete_system.C;
D_discrete = Discrete_system.D;

Np = 40;
t = 0:Step_time:15;
Nc = 15;
n = size(A, 1);
q = size(C, 1);
m = size(B, 2);
F = zeros(q*Np,n);
for i = 1:Np
    F(q*i-q+1:q*i, :) = C_discrete*(A_discrete)^i;
end

Phi = zeros(q*Np,m*Nc);
for i = 1:Np
    for j = 1:i
        Phi(q*i-q+1:q*i, m*j-m+1:m*j) = C_discrete*(A_discrete)^(i-j)*B_discrete;
    end
end
Phi = Phi(:, 1:Nc*m);
Nt=numel(t);
Rbar_s= zeros(12,Nt);
Rbar_s(7, :)=5*sin(t);
Rbar_s(9, :)=5*cos(t);
Rbar_s(5, :)=0.1*ones(1, Nt);
Rbar_s(11, :)=10*t;
u = zeros(m, Nt);
x = zeros(n, Nt);
x(:,1) = zeros(n, 1);
y = zeros(q, Nt);
Q = 200;
R = 10;
Fval=zeros(Nt,1);

for i = 1:Nt-1

    du = (Phi'*Phi+R*size(Phi,2))\(Phi'*(repmat(Rbar_s(:, i), Np, 1)-F*x(:, i)));
    u(:, i) = du(1:m);


    x(:, i+1) = A_discrete*x(:, i) + B_discrete*(u(:, i));
end

figure(1);
plot(t,x(7,:),LineWidth=1.5)
hold on
plot(t,x(9,:),LineWidth=1.5)
hold on
plot(t,x(11,:),LineWidth=1.5)
grid on
legend("x","y","z")


figure(4);
plot(t,u(1:3, :),LineWidth=1.5)
legend("U1", "U2", "U3")
grid on



writematrix(x','A.xlsx')
writematrix(u','A.xlsx','Range',"M1:P"+string(size(x, 1)))