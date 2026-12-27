function T = runDistrict(file)
% Daily two-stage capacity model. Time is measured in working days.
if nargin<1, file='scenario.json'; end
p=jsondecode(fileread(file));
rng(p.seed,'twister');
Day=(1:p.days)';
Arrivals=accumarray(randi(p.days,p.volume,1),1,[p.days 1]);
Captured=zeros(p.days,1); Reviewed=Captured; Referral=Captured; Backlog=Captured;
q1=0; q2=0;
for d=1:p.days
    q1=q1+Arrivals(d);
    Captured(d)=min(q1,floor(480*p.stations/(p.capture*(1+p.retake))));
    q1=q1-Captured(d);
    q2=q2+Captured(d);
    Reviewed(d)=min(q2,floor(480*p.doctors/p.review));
    q2=q2-Reviewed(d);
    Referral(d)=sum(rand(Reviewed(d),1)<p.referral);
    Backlog(d)=q1+q2;
end
assert(sum(Reviewed)+Backlog(end)==p.volume);
T=table(Day,Arrivals,Captured,Reviewed,Referral,Backlog);
writetable(T,'district_matlab.csv');
end
