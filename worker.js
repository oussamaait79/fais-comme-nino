/* Détection de silhouette hors de la page : la vidéo reste fluide pendant le calcul. */
const MP='https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3';
const MODEL='https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';
importScripts(MP+'/vision_bundle.js');
let lm=null,last=0;
onmessage=async e=>{
  const m=e.data;
  if(m.type==='init'){
    try{
      const {PoseLandmarker,FilesetResolver}=self.Vision;
      const files=await FilesetResolver.forVisionTasks(MP+'/wasm');
      lm=await PoseLandmarker.createFromOptions(files,{baseOptions:{modelAssetPath:MODEL,delegate:'CPU'},runningMode:'VIDEO',numPoses:1,minPoseDetectionConfidence:.4,minPosePresenceConfidence:.4,minTrackingConfidence:.4});
      postMessage({type:'ready'});
    }catch(err){postMessage({type:'error',msg:String(err&&err.message||err)})}
  }else if(m.type==='frame'){
    const t0=performance.now();let L=null;
    try{const ts=Math.max(m.ts,last+1);last=ts;const r=lm.detectForVideo(m.bmp,ts);const p=r.landmarks&&r.landmarks[0];if(p)L=p.map(q=>({x:q.x,y:q.y,visibility:q.visibility}))}catch(err){}
    try{m.bmp.close()}catch(err){}
    postMessage({type:'res',L,ms:performance.now()-t0});
  }
};
