function mdl=buildDistrict(file)
% Reusable, discrete daily queue network using standard Simulink blocks.
if nargin<1, file='scenario.json'; end
p=jsondecode(fileread(file));
T=runDistrict(file);
mdl='RetinaDistrict';
assert(~bdIsLoaded(mdl) && ~isfile([mdl '.slx']),'Use a clean output directory and close existing models.');
load_system('simulink'); new_system(mdl);
set_param(mdl,'SolverType','Fixed-step','Solver','FixedStepDiscrete','FixedStep','1','StopTime',num2str(p.days-1));
scope=get_param(mdl,'ModelWorkspace');
assignin(scope,'visits',[(0:p.days-1)' T.Arrivals]);
add_block('simulink/Sources/From Workspace',[mdl '/Arrivals'],'VariableName','visits','SampleTime','1','Interpolate','off','Position',[25 100 110 135]);
stage('Capture',160,'Arrivals',floor(480*p.stations/(p.capture*(1+p.retake))));
stage('Review',545,'CaptureServed',floor(480*p.doctors/p.review));
add_block('simulink/Math Operations/Sum',[mdl '/Backlog'],'Inputs','++','Position',[930 220 960 255]);
wire('CaptureQueue/1','Backlog/1'); wire('ReviewQueue/1','Backlog/2');
add_block('simulink/Math Operations/Gain',[mdl '/ExpectedReferrals'],'Gain',num2str(p.referral),'Position',[928 100 992 142]);
wire('ReviewServed/1','ExpectedReferrals/1');
for item={'Backlog','ExpectedReferrals'}
    signal=item{1}; pos=get_param([mdl '/' signal],'Position');
    add_block('simulink/Sinks/To Workspace',[mdl '/Log' signal],'VariableName',['log' signal],'SaveFormat','Array','Position',[1050 pos(2) 1180 pos(4)]);
    wire([signal '/1'],['Log' signal '/1']);
end
set_param(mdl,'SimulationCommand','update');
save_system(mdl,[mdl '.slx']);
out=sim(mdl,'ReturnWorkspaceOutputs','on');
assert(isequal(out.logBacklog(:),T.Backlog),'Daily queue regression failed');
    function stage(name,x,input,capacity)
        block=@(suffix) [mdl '/' name suffix];
        add_block('simulink/Math Operations/Sum',block('Demand'),'Inputs','++','Position',[x 100 x+30 135]);
        add_block('simulink/Sources/Constant',block('Capacity'),'Value',num2str(capacity),'Position',[x+48 34 x+109 64]);
        add_block('simulink/Math Operations/MinMax',block('Served'),'Function','min','Inputs','2','Position',[x+145 96 x+205 140]);
        add_block('simulink/Math Operations/Sum',block('Queue'),'Inputs','+-','Position',[x+249 203 x+280 240]);
        add_block('simulink/Discrete/Unit Delay',block('Carry'),'InitialCondition','0','SampleTime','1','Position',[x+95 270 x+145 310]);
        wire([input '/1'],[name 'Demand/1']); wire([name 'Carry/1'],[name 'Demand/2']);
        wire([name 'Capacity/1'],[name 'Served/1']); wire([name 'Demand/1'],[name 'Served/2']);
        wire([name 'Demand/1'],[name 'Queue/1']); wire([name 'Served/1'],[name 'Queue/2']);
        wire([name 'Queue/1'],[name 'Carry/1']);
    end
    function wire(a,b)
        add_line(mdl,a,b,'autorouting','on');
    end
end
