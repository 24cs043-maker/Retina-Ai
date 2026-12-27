function info=analyzeRetina(inputFile,outDir,networkFile)
% Research inspection. Optional MAT file must contain a compatible dlnetwork named net.
if ~exist(outDir,'dir'), mkdir(outDir); end
I=im2uint8(imread(inputFile));
assert(size(I,3)==3 && min(size(I,[1,2]))>=224,'Expected RGB fundus photograph.');
g=I(:,:,2);
roi=imerode(max(I,[],3)>20,strel('disk',max(2,round(size(g,1)/50)),0));
info.coverage=nnz(roi)/numel(g);
info.brightness=mean(double(g(roi)));
info.contrast=std(double(g(roi)));
info.sharpness=var(imfilter(double(g),fspecial('laplacian',0),'replicate'),0,'all');
info.passed=info.coverage>.3 && info.sharpness>=8 && info.brightness>25 && info.brightness<225 && info.contrast>12;
info.scope='Research only. Verify fundus origin independently. No clinical gradability claim.';
if info.passed
    enhanced=adapthisteq(medfilt2(g,[3 3]),'ClipLimit',0.012);
    radius=max(3,round(min(size(g))/48));
    vessels=imbothat(enhanced,strel('disk',radius,0));
    mask=bwareaopen((vessels>prctile(vessels(roi),94)) & roi,round(radius*1.5));
    info.vesselFraction=nnz(mask)/nnz(roi);
    imwrite(enhanced,fullfile(outDir,'enhanced.png'));
    imwrite(mask,fullfile(outDir,'vessel_candidates.png'));
    if nargin>2
        model=load(networkFile,'net');
        X=imresize(I,224/max(size(I,[1,2])));
        canvas=zeros(224,224,3,'single');
        y=floor((224-size(X,1))/2); x=floor((224-size(X,2))/2);
        canvas(y+(1:size(X,1)),x+(1:size(X,2)),:)=single(X);
        scores=extractdata(predict(model.net,dlarray(canvas,'SSCB')));
        assert(numel(scores)==5 && all(isfinite(scores(:))) && all(scores(:)>=0) && abs(sum(scores(:))-1)<1e-3);
        info.scores=scores(:)';
    end
end
fid=fopen(fullfile(outDir,'metrics.json'),'w');
assert(fid>=0); cleaner=onCleanup(@()fclose(fid));
fprintf(fid,'%s',jsonencode(info));
end
