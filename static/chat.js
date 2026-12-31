import {get,submit,explain} from './transport.js'
import {openProgram,talkName} from './program.js'

const el=id=>document.getElementById(id)
const feed=el('feed'), state=el('state'), answer=el('question')
let conversation,controller,version=0,busy=false
const mobile=window.matchMedia('(max-width:780px)')
el('history').open=!mobile.matches
mobile.onchange=()=>{el('history').open=!mobile.matches}
const localTime=new Intl.DateTimeFormat('ru-RU',{day:'2-digit',month:'2-digit',year:'numeric',hour:'2-digit',minute:'2-digit',timeZone:'Europe/Moscow'})
const talkNames=new Map()
async function loadNames(){
 if(talkNames.size)return
 for(const talk of await get('/program'))talkNames.set(talk.id,talkName(talk))
}
function readable(text){
 return text.replace(/(?<![\p{L}\d])([TТD]|talk-|rule-)(\d+)(?![\p{L}\d])/gu,(_,kind,number)=>{
  if(kind==='D'||kind==='rule-')return 'правила конференции'
  const id=Number(number)
  return talkNames.get('talk-'+String(id).padStart(3,'0'))||talkNames.get('T'+id)||'этот доклад'
 })
}

function stamp(p,seconds){
 const time=document.createElement('time')
 time.textContent=seconds?localTime.format(new Date(seconds*1000)):'Время не сохранено'
 p.append(time)
}
function post(text,mine=false,seconds=Date.now()/1000){
 const p=document.createElement('p')
 p.textContent=text
 if(mine)p.className='mine'
 if(text)stamp(p,seconds)
 feed.append(p)
 feed.scrollTop=feed.scrollHeight
 return p
}
function pick(options,code,archived=false,refresh=false){
 const talk=talkNames.get(code)
 feed.querySelector('.seats')?.remove()
 if(!talk||(!options?.length&&!refresh))return
 const group=document.createElement('div')
 group.className='row seats'
 function action(label,message){
  const button=document.createElement('button')
  button.textContent=label
  button.onclick=()=>send(message)
  group.append(button)
 }
 if(!archived){
  const seats=options.filter(value=>value!=='онлайн')
  if(seats.length){
   const select=document.createElement('select')
   select.setAttribute('aria-label','Свободные места')
   select.add(new Option('Выбрать место','',true,true))
   for(const seat of seats)select.add(new Option(seat,seat))
   select.onchange=()=>{if(select.value)send('Запиши меня на доклад '+talk+', место '+select.value)}
   group.append(select)
  }
  if(options.includes('онлайн'))action('Участвовать онлайн','Запиши меня на доклад '+talk+' онлайн')
 }
 action('Обновить места','Какие места свободны на докладе '+talk+'?')
 feed.append(group)
 feed.scrollTop=feed.scrollHeight
}
function render(r,bubble){
 const p=bubble||post('')
 p.textContent=readable(r.text)
 p.classList.toggle('error',['error','denied','unavailable'].includes(r.status))
 p.classList.toggle('success',['booked','cancelled'].includes(r.status))
 if(r.image?.startsWith('data:image/svg+xml;base64,')){
 const img=document.createElement('img')
 img.alt='Схема зала на момент сообщения'+(r.options?.length?'. Доступны '+r.options.join(', '):'')
 p.classList.add('diagram')
 img.onload=()=>feed.scrollTop=feed.scrollHeight
 img.src=r.image
 p.append(img)
 }
 stamp(p,r.answered_at)
 if(r.token && r.selection){
  const card=el('confirmation').content.cloneNode(true)
  card.querySelector('#selection').textContent=readable(r.selection)
  const accept=card.querySelector('#accept')
  const release=card.querySelector('#release')
  accept.textContent=({cancel:'Подтвердить отмену',change:'Подтвердить замену'})[r.kind]||'Подтвердить запись'
  release.textContent=r.kind==='book'?'Отменить выбор':'Оставить запись'
  accept.onclick=()=>send(accept.textContent,'accept',r.token)
  release.onclick=()=>send(release.textContent,'release',r.token)
  feed.append(card)
 }
 feed.scrollTop=feed.scrollHeight
}
function suggest(labels){
 feed.querySelector('.prompts')?.remove()
 if(!labels?.length)return
 const group=document.createElement('div')
 group.className='row prompts'
 for(const label of labels.map(readable)){
 const button=document.createElement('button')
 button.textContent=label
 button.onclick=()=>{answer.value=label;answer.focus()}
 group.append(button)
 }
 feed.append(group)
 feed.scrollTop=feed.scrollHeight
}

function status(text,error=false){
 state.classList.toggle('error',error)
 state.textContent=text
}

async function safe(task){
 const v=version
 try{await task()}catch(error){if(v===version)status(explain(error),true)}
}

async function dialogs(){
 const v=version,items=await get('/dialogs')
 if(v!==version)return
 el('dialogs').replaceChildren()
 for(const item of items){
 const b=document.createElement('button')
 b.textContent=readable(item.title)
 b.title=b.textContent
 b.classList.toggle('active',conversation===item.id)
 b.onclick=()=>openChat(item.id)
 el('dialogs').append(b)
 }
}
async function openChat(id){
 if(busy)return
 if(mobile.matches)el('history').open=false
 const v=++version
 conversation=id||crypto.randomUUID()
 feed.replaceChildren()
 el('dialogs').replaceChildren()
 status('')
 answer.value=''
 answer.disabled=false
 safe(async()=>{await loadNames();if(v===version)await dialogs()})
 if(!id){post('Здравствуйте! Я помощник участника научной конференции «Математические методы анализа данных». Помогу подобрать доклады, найти зал и записаться на очное выступление или трансляцию. Для регистрации нажмите «Подтвердить запись» после выбора места.\n\nКакие темы вас интересуют? Если вы свободны только в определённое время, подберу доклады с учётом расписания.')
 suggest(['Какие есть секции?', 'Где получить бейдж?', 'Что послушать про агентов?'])
 return}
 await safe(async()=>{
 answer.disabled=true
 await loadNames()
 const history=await get('/history?conversation='+encodeURIComponent(id))
 if(v!==version)return
 for(const row of history){
 post(readable(row.message),true,row.result.sent_at||null)
 render(row.result)
 if(row.notice)status(row.notice,true)
 }
 const last=history.at(-1)?.result
 suggest(last?.suggestions)
 pick(last?.options,last?.pending||last?.sources?.[0],true,Boolean(history.at(-1)?.notice))
 })
 if(v===version)answer.disabled=false
}
el('reset').onclick=el('person').onchange=()=>openChat()
const submitButton=el('submit')
function setBusy(value){
 busy=value
 for(const x of document.querySelectorAll('main input,main button,main select,.debug select,.debug input')){
  if(x!==submitButton && x!==el('program'))x.disabled=value
 }
 submitButton.textContent=value?'Остановить':'Отправить'
 submitButton.classList.toggle('cancel',value)
 state.classList.toggle('busy',value)
 for(const button of document.querySelectorAll('.card button'))button.disabled=value

}
async function send(message,choice,confirm=null){
 if(busy)return
 suggest([])
 pick([])
 controller=new AbortController()
 const stream=el('stream').checked
 const body={conversation,request_id:crypto.randomUUID(),message,choice,confirm}
 const question=post(readable(message),true)
 answer.value=''
 setBusy(true)
 status(stream?'Подключаюсь к серверу…':'Жду ответа сервера…')
 let bubble,partial=''
 try{
  const result=await submit(body,stream,controller,status,text=>{
   bubble??=post('')
   status('Получаю ответ…')
   partial+=text
   bubble.textContent=readable(partial)
   bubble.scrollIntoView({block:'nearest'})
  })
  el('decision')?.remove()
  if(result.sent_at){
   question.querySelector('time')?.remove()
   stamp(question,result.sent_at)
  }
  if(result.options?.length && !talkNames.size)await safe(loadNames)
  render(result,bubble)
  suggest(result.suggestions)
  pick(result.options,result.sources?.[0])
  status(result.status==='error'?'Не удалось завершить запрос.':'',result.status==='error')
  safe(dialogs)
 }catch(error){
  if(bubble)bubble.remove()
  if(!choice)answer.value=message
  status(explain(error),true)
 }finally{
  setBusy(false)
  if(!document.querySelector('dialog').open)answer.focus()
 }
}
document.querySelector('form').onsubmit=e=>{
 e.preventDefault()
 if(busy){controller.abort();return}
 if(answer.value.trim())send(answer.value.trim())
}
el('program').onclick=()=>safe(()=>openProgram(send))
el('mine').onclick=()=>send('Мои записи')
openChat()
