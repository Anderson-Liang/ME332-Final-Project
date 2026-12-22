"""Exercise the semantic page with a minimal DOM and stubbed local HTTP."""
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
JS = r'''
const fs=require('fs'), vm=require('vm'), assert=require('assert');
const html=fs.readFileSync(process.argv[1], 'utf8');
const code=html.match(/<script>([\s\S]*?)<\/script>/)[1];
const elements={};
function element(){return {textContent:'',value:'',disabled:false,children:[],
 append(x){this.children.push(x)}, prepend(x){this.children.unshift(x)},
 replaceChildren(){this.children=[]},addEventListener(name,fn){this['on'+name]=fn}}}
const document={getElementById(id){return elements[id] ||= element()},createElement(){return element()}};
let label, pending, executable=true, executions=0, phase='idle';
const fetch=async (url,options)=>({ok:true,json:async()=>{
 if(url==='/state') return {busy:false,message:'ready',gait:'idle',held:'empty',pose:[0,0,.24,0,0],step:0,total:0,odom_age:0,phase};
 if(url==='/semantic') {await pending;return {token:'a'.repeat(32),label,executable}};
 if(url==='/cancel'||url==='/reset')return {ok:true};
 if(url==='/execute') {executions++;return {ok:true}};
 throw Error(url);
}});
const context=vm.createContext({document,fetch,console,setTimeout(){},Date,Number,Math,JSON});
vm.runInContext(code,context);
const tick=()=>new Promise(resolve=>setImmediate(resolve));
async function parse(actions,intent='navigate', canExecute=true,issue=null,target=null){
 label={intent,target,actions,issue}; executable=canExecute;
 elements.text.value='测试'; await elements.parse.onclick(); await tick();
}
(async()=>{
 await tick();
 for (const [direction,degrees,expected] of [['left',90,'原地左转 90°'],['right',45,'原地右转 45°'],['right',270,'原地右转 270°']]) {
  await parse([{action:'rotate',direction,degrees}]);
  assert.equal(elements.interpretation.textContent,'原地转向任务');
  assert.equal(elements.actions.children[0].textContent,expected);
  assert.equal(elements.execute.disabled,false);
 }
 await parse([{action:'move',via:'corridor',to:'east'},{action:'rotate',direction:'left',degrees:90}]);
 assert.equal(elements.interpretation.textContent,'导航和转向任务');
 assert.equal(elements.actions.children[1].textContent,'原地左转 90°');
 await parse([{action:'future_action'}]);
 assert.equal(elements.execute.disabled,true);
 assert.match(elements.feedback.textContent,/禁止执行/);
 await elements.execute.onclick();assert.equal(executions,0);
 await parse([{action:'rotate',direction:'sideways',degrees:45}]);
 assert.equal(elements.execute.disabled,true);
 await parse([{action:'rotate',direction:'left',degrees:361}]);
 assert.equal(elements.execute.disabled,true);
 await parse([], 'clarify', false, 'angle');
 assert.match(elements.interpretation.textContent,/补充转向角度/);
 assert.equal(elements.execute.disabled,true);
 assert(elements.examples.children.some(x=>x.textContent.includes('右转45度')));
 await parse([], 'clarify', false, 'source');
 assert.match(elements.interpretation.textContent,/起点.*楼梯东侧/);
 assert.equal(elements.execute.disabled,true);
 for (const [source,color,expected] of [['start','red','起点的红球'],['east','green','楼梯东侧的绿色圆柱'],['east','blue','楼梯东侧的蓝色方块']]) {
  await parse([{action:'pick'}],'transport',true,null,{source,color});
  assert(elements.interpretation.textContent.includes(expected));
  assert(elements.actions.children[0].textContent.includes(expected));
 }
 assert(elements.examples.children.some(x=>x.textContent.includes('起点的红球带过楼梯')));
 elements.text.value='另一条指令';elements.text.oninput();
 assert.equal(elements.execute.disabled,true);
 assert.equal(elements.interpretation.textContent,'尚未解析');
 assert.equal(elements.json.textContent,'{}');
 assert.equal(elements.actions.children.length,0);
 for(const button of ['reset','cancel']){
  let release;
  pending=new Promise(done=>{release=done});
  const task=parse([{action:'pick'}],'transport',true,null,{source:'start',color:'red'});
  await tick();await elements[button].onclick();
  await context.poll();release();await task;
  assert.equal(elements.execute.disabled,true);
  assert.equal(elements.actions.children.length,0);
  await elements.execute.onclick();assert.equal(executions,0);
 }
 await parse([{action:'rotate',direction:'left',degrees:90}]);
 phase='completed';await context.poll();
 assert.equal(elements.execute.disabled,true);
 await elements.execute.onclick();assert.equal(executions,0);
 phase='idle';await context.poll();
 assert.equal(elements.execute.disabled,true);
 await parse([{action:'rotate',direction:'left',degrees:90}]);
 await elements.execute.onclick();await elements.execute.onclick();
 assert.equal(executions,1);
 console.log('semantic web UI checks passed');
})().catch(err=>{console.error(err);process.exit(1)});
'''


def test_formal_and_script_pages_match():
    assert (ROOT/'src/me332_project/web/index.html').read_bytes() == (ROOT/'scripts/semantic_sim_window.html').read_bytes()


def test_semantic_ui_actions_and_blocking():
    result = subprocess.run(['node', '-e', JS, str(ROOT/'src/me332_project/web/index.html')],
                            capture_output=True, text=True, timeout=10)
    assert result.returncode == 0, result.stdout + result.stderr
