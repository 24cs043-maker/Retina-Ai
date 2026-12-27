function mdl=buildEvents(file)
% SimEvents comparison with constant interarrival and service durations.
if nargin<1, file='scenario.json'; end
p=jsondecode(fileread(file));
mdl='RetinaEvents';
assert(~bdIsLoaded(mdl) && ~isfile([mdl '.slx']),'Use a clean output directory.');
load_system('simeventslib'); load_system('simulink');
new_system(mdl);
period=p.days*480/p.volume;
set_param(mdl,'StopTime',num2str(480*p.days-period/2,16));
blocks={'Entity Generator','Entity Queue','Entity Server','Entity Queue','Entity Server','Entity Terminator'};
names={'Patients','Waiting','Imaging','ReadingQueue','ClinicalReview','Exit'};
for i=1:numel(names)
    sources=find_system('simeventslib','LookUnderMasks','all','FollowLinks','on','Type','Block','Name',blocks{i});
    if isempty(sources) && strcmp(blocks{i},'Entity Queue')
        sources=find_system('simeventslib','Type','Block','Name','Queue');
    end
    assert(~isempty(sources),'SimEvents library block unavailable: %s',blocks{i});
    x=30+155*(i-1);
    dest=[mdl '/' names{i}];
    add_block(sources{1},dest,'Position',[x 110 x+100 185]);
    if i==1
        set_param(dest,'Period',num2str(period,16),'GenerateEntityAtSimulationStart','on');
    elseif any(i==[2 4])
        set_param(dest,'Capacity',num2str(p.volume));
    elseif i==3
        set_param(dest,'Capacity',num2str(p.stations),'ServiceTimeValue',num2str(p.capture*(1+p.retake),16));
    elseif i==5
        set_param(dest,'Capacity',num2str(p.doctors),'ServiceTimeValue',num2str(p.review,16));
    end
    if i>1
        prev=get_param([mdl '/' names{i-1}],'PortHandles');
        curr=get_param(dest,'PortHandles');
        if ~isempty(prev.RConn) && ~isempty(curr.LConn)
            add_line(mdl,prev.RConn(1),curr.LConn(1),'autorouting','on');
        else
            add_line(mdl,prev.Outport(1),curr.Inport(1),'autorouting','on');
        end
    end
end
set_param([mdl '/ClinicalReview'],'NumberEntitiesDeparted','on');
add_block('simulink/Sinks/To Workspace',[mdl '/Completed'],'VariableName','completed','Position',[825 15 925 55]);
ports=get_param([mdl '/ClinicalReview'],'PortHandles'); sink=get_param([mdl '/Completed'],'PortHandles');
add_line(mdl,ports.Outport(end),sink.Inport(1),'autorouting','on');
set_param(mdl,'SimulationCommand','update');
save_system(mdl,[mdl '.slx']);
end
